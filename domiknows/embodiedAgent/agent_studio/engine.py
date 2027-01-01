"""Model and symbolic adapters run only inside an isolated run directory."""

import dataclasses
import json
import os
import time
from pathlib import Path


def emit(kind, **fields):
    if kind == "checkpoint" and fields.get("file"):
        from .worker import digest

        fields["sha256"] = digest(fields["file"])
    with open("events", "a", encoding="utf8") as f:
        print(
            json.dumps(dict(time=time.time(), kind=kind, **fields), default=str), file=f
        )


def world_digest():
    from .worker import digest

    return digest("world.json") if Path("world.json").exists() else None


def ranker(agent, job, examples):
    """Learn next-action scores from demonstrations, constrain decoding by transitions."""
    import torch

    from domiknows.embodiedAgent.lifecycle import load_checkpoint

    torch.manual_seed(job["seed"])
    device = "cuda" if job.get("gpu") is not None else "cpu"
    names = sorted(agent.config["actions"])
    keys = sorted(set(agent.readers) | set(agent.config.get("predicates", ())))
    words = sorted(
        {w for x in examples for w in x.get("instruction", "").lower().split()}
    )
    saved = None
    if Path("input.pt").exists():
        saved = load_checkpoint("input.pt")
        if saved["manifest"] != agent.manifest:
            raise ValueError("Checkpoint does not match the agent version")
        if job.get("resume") and saved.get("world_sha256") != world_digest():
            raise ValueError("Checkpoint world, engine or training scenes have changed")
        words = saved["words"]
    model = torch.nn.Linear(len(keys) + len(words), len(names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=job["lr"])
    if saved:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])

    def features(facts, instruction):
        tokens = instruction.lower().split()
        return [float(bool(facts.get(k))) for k in keys] + [
            float(w in tokens) for w in words
        ]

    if job["operation"] == "train":
        rows, labels, masks = [], [], []
        for sample in examples:
            with agent.episode(
                sample["observation"], sample.get("instruction", ""), scene=sample.get("scene")
            ) as ep:
                plan = sample.get("demonstration") or ep.plan()
                if not ep.validate(plan).accepted:
                    raise ValueError("Invalid training demonstration")
                facts = ep.facts
                for i, action in enumerate(plan):
                    rows.append(features(facts, ep.instruction))
                    labels.append(names.index(action["name"]))
                    masks.append(
                        [
                            any(
                                ep.transition(
                                    {"name": n, "params": p}, facts, i, "planning"
                                )[0].accepted
                                for p in agent.config["actions"][n].get(
                                    "candidates", [{}]
                                )
                            )
                            for n in names
                        ]
                    )
                    _, facts = ep.transition(action, facts, i, "planning")
        if not rows:
            raise ValueError("Training requires at least one transition")
        x = torch.tensor(rows, device=device)
        y = torch.tensor(labels, device=device)
        mask = torch.tensor(masks, device=device)

        def batches(stage):
            if stage["name"] == "reinforcement":
                with torch.no_grad():
                    choice = torch.distributions.Categorical(logits=model(x)).sample()
                yield {
                    "inputs": x,
                    "labels": choice,
                    "advantage": (choice == y).float() * 2 - 1,
                }
            else:
                yield {"inputs": x, "labels": y, "allowed": mask}

        stages = [
            dict(stage, epochs=1)
            for stage in agent.stages
            for _ in range(stage.get("epochs", job["epochs"]))
        ]
        start = saved["epoch"] if saved else 0
        if saved:
            torch.set_rng_state(saved["rng"])
            if device == "cuda" and saved.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(saved["cuda_rng"])
        for i in range(start, len(stages)):
            agent.stages = [stages[i]]
            emit("stage", stage=stages[i]["name"], epoch=i, total=len(stages))
            result = agent.train(model, optimizer, batches)[0]
            accuracy = (model(x).argmax(-1) == y).float().mean().item()
            target = f"epoch-{i + 1}.pt"
            torch.save(
                {
                    "manifest": agent.manifest,
                    "world_sha256": world_digest(),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "words": words,
                    "epoch": i + 1,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state()
                    if device == "cuda"
                    else None,
                },
                "partial.tmp",
            )
            os.replace("partial.tmp", target)
            emit(
                "checkpoint",
                file=target,
                epoch=i + 1,
                total=len(stages),
                stage=result["stage"],
                loss=result["loss"],
                training_accuracy=accuracy,
                lr=optimizer.param_groups[0]["lr"],
            )
            if Path("pause").exists() and i + 1 < len(stages):
                return "paused"
        return "completed"

    def predict(ep):
        facts, plan = ep.facts, []
        for i in range(min(agent.config.get("max_tokens", 128), 512)):
            if ep.goal(facts):
                break
            with torch.no_grad():
                scores = model(
                    torch.tensor(features(facts, ep.instruction), device=device)
                )
            for idx in scores.argsort(descending=True).tolist():
                n = names[idx]
                for params in agent.config["actions"][n].get("candidates", [{}]):
                    action = {"name": n, "params": params}
                    verdict, new = ep.transition(action, facts, i, "planning")
                    if verdict.accepted and new != facts:
                        plan.append(action)
                        facts = new
                        break
                else:
                    continue
                break
            else:
                break
        return plan

    return predict


def execute(job):
    from .catalog import bind_dataset

    bind_dataset(job)
    import sys
    from importlib.metadata import distributions

    packages = {p.name: p.version for p in distributions() if p.name}
    Path("environment.json").write_text(
        json.dumps({"python": sys.version, "packages": packages}, sort_keys=True)
    )
    emit(
        "environment",
        python=sys.version.split()[0],
        torch=packages.get("torch"),
        source=job.get("snapshot"),
    )
    if job.get("adapter", "builtin") != "builtin":
        from importlib.metadata import entry_points

        plugins = entry_points(group="domiknows.studio", name=job["adapter"])
        if len(plugins) != 1:
            raise ValueError("Install the selected agent adapter on this host")
        return next(iter(plugins)).load()(job, Path("agent.yaml"), emit)
    from domiknows.embodiedAgent import EmbodiedAgent
    from domiknows.embodiedAgent.config import load
    from domiknows.embodiedAgent.execution import NoPlan

    cfg = load(Path("agent.yaml"))
    scenes = [s.get("scene", (s.get("observation") or {}).get("scene")
                    if isinstance(s.get("observation"), dict) and "extends" not in cfg else None)
              for s in job.get("samples", ())]
    if cfg.get("world") or any(scene is not None for scene in scenes):
        from domiknows.embodiedAgent.world_model import World
        from domiknows.embodiedAgent.reasoning import VERSION
        world = World(cfg)
        if job["operation"] == "validate":
            world.graph()
            world.scene({})
        if "extends" in cfg or job["operation"] == "validate":
            for scene in scenes:
                if scene is not None:
                    world.scene(scene)
        record = dict(engine=VERSION, vocabulary=world.vocab, settings=world.settings,
                      effective=world.effective, scenes=scenes)
        Path("world.json").write_text(json.dumps(record, sort_keys=True), encoding="utf8")
        emit("world", engine=VERSION, profiles=world.settings.get("use", []),
             effective=world.effective, sha256=world_digest())
    if "extends" in cfg:
        from .native import run

        return run(job, cfg)
    agent = EmbodiedAgent.from_config(cfg)
    emit("validated", manifest=agent.manifest)
    if job["operation"] == "validate":
        return "completed"
    samples = job["samples"]
    if job["operation"] == "train":
        return ranker(agent, job, samples)
    predict = ranker(agent, job, samples) if Path("input.pt").exists() else None
    for ix, sample in enumerate(samples):
        with agent.episode(sample["observation"], sample.get("instruction", ""), scene=sample.get("scene")) as ep:
            try:
                plan = (
                    sample["proposal"]
                    if "proposal" in sample
                    else predict(ep)
                    if predict
                    else ep.plan()
                )
            except NoPlan as e:
                emit("prediction", sample=ix, accepted=False, reason=str(e), trace=[])
                continue
            result = ep.validate(plan)
            facts, trace = ep.facts, []
            for i, action in enumerate(plan):
                verdict, after = ep.transition(action, facts, i, "dispatch")
                trace.append(
                    dict(
                        action=action,
                        before=facts,
                        after=after if verdict.accepted else facts,
                        **dataclasses.asdict(verdict),
                    )
                )
                if not verdict.accepted:
                    break
                facts = after
            emit(
                "prediction",
                sample=ix,
                trace=trace,
                plan=plan,
                simulated_goal=ep.goal(facts),
                task_success=ep.goal(facts)
                and result.accepted
                and all(s["accepted"] for s in trace),
                **dataclasses.asdict(result),
            )
    return "completed"
