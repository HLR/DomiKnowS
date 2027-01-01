"""Benchmark adapters. Reference labels are consumed only in training or explicit replay."""

import dataclasses
import importlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from .engine import emit


def run(job, cfg):
    from test_regr.embodied_runtime import build_agent, planner_context
    from test_regr.JointEmbodiedAgentInterface.utils import framework_replay as ref

    domain = cfg["extends"]
    operation = job["operation"]
    joint = job["joint"]
    mode = "joint" if joint else "standalone"
    for name in ("eai", "vlabench"):
        if name != domain:
            shutil.copyfile(
                Path(__file__).parents[1] / "examples" / (name + ".yaml"),
                name + ".yaml",
            )
    shutil.copyfile("agent.yaml", domain + ".yaml")
    agent = build_agent(domain, directory=Path.cwd())
    emit("validated", manifest=agent.manifest)
    if operation == "validate":
        return "completed"
    if operation == "replay":
        ref.main(
            ["references.jsonl", "--config", str(Path.cwd()), *job["args"]],
            mode=mode,
            domain=domain,
        )
        with open("references.jsonl") as stream:
            for i, line in enumerate(stream):
                row = json.loads(line)
                emit(
                    "reference",
                    index=i,
                    accepted=row.get("selected", row["reason"] == "accepted"),
                    reason=row["reason"],
                    pending=row.get("pending", []),
                    violations=row.get("violations", []),
                )
        return "completed"
    if operation.startswith("native"):
        module = (
            "JointEmbodiedAgentInterface"
            if joint
            else {
                "eai": "EmbodiedAgentInterface",
                "vlabench": "VLABenchAgentInterface",
            }[domain]
        )
        train = operation == "native-train"
        command = (
            ("train-agent" if train else "evaluate-planning")
            if joint
            else (
                ("--train" if train else "--evaluate")
                if domain == "eai"
                else ("train-planner" if train else "evaluate-planner")
            )
        )
        if joint and not train and (domain == "eai" or "--both-domains" in job["args"]):
            command = "validate-joint"
        if command == "train-planner" and "--controller-steps" in job["args"]:
            command = "train-controller"
        if command == "evaluate-planner" and "--simulator-rollouts" in job["args"]:
            command = "rollout"
        main = importlib.import_module("test_regr." + module + ".main")
        argv = [
            command,
            *job["args"],
            "--agent-config",
            str(Path.cwd()),
            "--safety-profile",
            cfg["profile"],
        ]
        import os

        import torch

        if "--sample-control" in argv and "--simulator-rollouts" in argv:
            argv.remove("--sample-control")
            os.environ["STUDIO_SAMPLE_CONTROL"] = "1"
        else:
            os.environ.pop("STUDIO_SAMPLE_CONTROL", None)
        if "--previous-recovery" in argv and "--simulator-rollouts" in argv:
            argv.remove("--previous-recovery")
            os.environ["STUDIO_RECOVERY_BASELINE"] = "1"
        else:
            os.environ.pop("STUDIO_RECOVERY_BASELINE", None)
        gpu = job.get("gpu")
        if gpu is not None:
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Scheduled GPU is unavailable or not isolated")
            emit(
                "cuda",
                physical=gpu,
                visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
                model=torch.cuda.get_device_name(0),
                pid=os.getpid(),
                stage=command,
            )
        emit("stage", stage=command, argv=argv)
        if operation == "native-live":
            from test_regr.JointEmbodiedAgentInterface import studio_live
            provenance = Path("training-runtime.json")
            if provenance.exists():
                emit("training_runtime", **json.loads(provenance.read_text(encoding="utf8")))
            if not joint and job["samples"][0]["domain"] != domain:
                raise ValueError("Selected checkpoint belongs to a different benchmark")
            if cfg["profile"] != "benchmark-compatible":
                raise ValueError("Live simulator sessions require benchmark-compatible planning")
            if "--progress-margin" in argv:
                i = argv.index("--progress-margin")
                del argv[i:i + 2]
            studio_live.run(job, main, argv, emit, validate_joint)
            return "completed"
        from torch.optim.optimizer import register_optimizer_step_post_hook

        from domiknows.embodiedAgent.guidance import training_margin
        from domiknows.embodiedAgent.lifecycle import observe_events

        margin = 0.0
        if "--progress-margin" in argv:
            index = argv.index("--progress-margin")
            margin = float(argv[index + 1])
            del argv[index : index + 2]
        steps = 0

        def stepped(optimizer, *_):
            nonlocal steps
            steps += 1
            emit(
                "optimizer",
                step=steps,
                stage=command,
                lr=optimizer.param_groups[0]["lr"],
                cuda_parameters=sum(
                    p.numel()
                    for group in optimizer.param_groups
                    for p in group["params"]
                    if p.is_cuda and p.grad is not None
                ),
            )

        archive = "--archive-decisions" in argv
        if archive:
            argv.remove("--archive-decisions")

        def observe(kind, **fields):
            if archive and kind == "decision":
                with open("decisions.jsonl", "a", encoding="utf8") as stream:
                    print(json.dumps(fields, default=str), file=stream)
            else:
                emit(kind, **fields)

        hook = register_optimizer_step_post_hook(stepped)
        try:
            with observe_events(observe), training_margin(margin):
                result = (
                    validate_joint(main, argv[1:])
                    if command == "validate-joint"
                    else main.main(argv)
                )
        finally:
            hook.remove()
            emit(
                "native_summary",
                stage=command,
                optimizer_steps=steps,
                peak_cuda_bytes=torch.cuda.max_memory_allocated()
                if gpu is not None
                else 0,
            )
        if isinstance(result, int) and result:
            raise RuntimeError(f"Native command exited with {result}")
        return "completed"
    rows = []
    runtime = None
    sample0 = job["samples"][0]
    if joint or domain == "eai":

        def load(steps):
            return ref.load_eai_dataset(
                "all", max_steps=steps, data_path=sample0.get("eai_path")
            )

        steps = max(r["reference_steps"] for r in load(2))
        rows = load(steps)
        runtime = (
            ref.joint(rows, steps)
            if joint
            else ref.settings.build_no_training_dfa(
                SimpleNamespace(max_steps=steps), rows
            )
        )
    if domain == "vlabench":
        if runtime is None:
            runtime = ref.build_constraint_runtime()
        indices = [s["example"] for s in job["samples"] if "example" in s]
        if indices:
            rows = ref.load_planning_examples(sample0["root"], limit=max(indices) + 1)
    agent = build_agent(domain, runtime, directory=Path.cwd())
    vocab = agent.domain.vocabulary
    samples = []
    for s in job["samples"]:
        row = rows[s["example"]] if "example" in s else s["observation"]
        context = planner_context(domain, row)
        if s.get("instruction"):
            context["instruction"] = s["instruction"]
        labels = None
        if operation == "train":
            if "demonstration" in s:
                labels = s["demonstration"]
            elif domain == "eai":
                labels = row["target_action_labels"].tolist()
                labels = labels[: labels.index(vocab.eos_label) + 1]
            else:
                tokens = ref.plan_to_tokens(
                    row.operation_sequence, row.entities, world=agent.domain.world
                )
                labels = [vocab.label_for_token(t) for t in tokens]
        samples.append((context, labels))
    return sequence(job, agent, samples, vocab)


def validate_joint(main, argv, *, live=None):
    """Rebuild the training schema and evaluate both heads from a fresh native load."""
    import argparse

    import torch

    from test_regr import embodied_runtime as agents

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--both-domains", action="store_true")
    parser.add_argument("--evaluation-planning-dir", type=Path)
    parser.add_argument("--simulator-rollouts", type=int)
    parser.add_argument("--rollout-start", type=int, default=0)
    parser.add_argument("--rollout-stop", type=int)
    parser.add_argument(
        "--eai-training-shard", nargs=2, type=int, metavar=("INDEX", "COUNT")
    )
    options, rest = parser.parse_known_args(argv)

    def evaluate(commands):
        args = main.build_parser().parse_args(
            ["train-agent", "--ce-dfa-only", *commands]
        )
        agents.configure(args, commands)
        main.apply_knowledge_argument(args)
        main.apply_holdout_arguments(args)
        device = torch.device(args.device or "cuda:0")
        torch.manual_seed(args.seed)
        runtime, train, valid, splits, _ = main._prepare(args, device)
        visual = (
            main.load_planning_examples(
                options.evaluation_planning_dir,
                correct_density=True,
                observation_mode=getattr(args, "observation_mode", "visual"),
            )
            if options.evaluation_planning_dir and not options.eai_training_shard
            else splits["validation"]
        )[: args.validation_limit]
        if not valid or not visual or args.validation_limit == 0:
            raise ValueError("Both native heads require nonempty validation splits")
        planner = main.JointQwenVLPlanner.from_pretrained(
            eai_vocabulary=runtime.eai_vocabulary,
            vlabench_vocabulary=runtime.vlabench_vocabulary,
            model_id=args.planner_model,
            load_in_4bit=args.load_in_4bit,
            decoder_hidden_size=args.planner_decoder_hidden_dim,
        )
        controller = main._controller(args, device)
        saved = main.load_joint_checkpoint(
            options.checkpoint,
            runtime=runtime,
            planner=planner,
            controller=controller,
            map_location=device,
        )
        planner.eval()
        controller.eval()
        planner.free_decoding = False
        emit("loaded", path=str(options.checkpoint), epoch=saved["epoch"])
        if live is not None:
            return live(runtime, planner)
        if options.simulator_rollouts is not None:
            from test_regr.VLABenchAgentInterface.main import measure_rollouts

            with runtime.domain_scope("vlabench"):
                measure_rollouts(
                    main._runtime_adapter(runtime, "vlabench"),
                    planner.for_domain("vlabench"),
                    controller,
                    args.control_source,
                    device,
                    options.simulator_rollouts,
                    args.seed,
                    start=options.rollout_start,
                    stop=options.rollout_stop,
                )
            return 0

        def eai(item, labels, metrics):
            gold = item["target_action_labels"].tolist()
            eos = runtime.eai_vocabulary.eos_label
            if eos in gold:
                gold = gold[: gold.index(eos) + 1]
            emit(
                "prediction",
                domain="eai",
                identifier=item.get("task_id"),
                plan=labels,
                exact_plan_match=labels == gold,
                recall=metrics.get("recall"),
                task_success=bool(metrics["is_success"]),
                generation_error=metrics.get("generation_error"),
                elapsed=metrics["elapsed_seconds"],
            )

        if options.eai_training_shard:
            p, n = options.eai_training_shard
            if not 0 <= p < n <= len(train):
                raise ValueError("Invalid training shard")
            valid = train[p::n]
        with torch.no_grad():
            eai_scores = main._evaluate_eai(
                planner,
                runtime,
                valid,
                limit=args.validation_limit,
                prediction_observer=eai,
            )
            if options.eai_training_shard:
                emit(
                    "evaluation",
                    eai=eai_scores,
                    training_shard=options.eai_training_shard,
                )
                return 0
            with runtime.domain_scope("vlabench"):
                vla_scores = main.evaluate_planner(
                    planner.for_domain("vlabench"),
                    visual,
                    main._runtime_adapter(runtime, "vlabench"),
                )
        emit("evaluation", eai=eai_scores, vlabench=vla_scores)
        print(json.dumps({"eai": eai_scores, "vlabench": vla_scores}, default=str))
        return 0

    return agents.command(("eai", "vlabench"), rest, evaluate)


def sequence(job, agent, samples, vocab):
    """Small instruction-conditioned position model, decoded strictly through the selected DFA."""
    import torch

    from domiknows.embodiedAgent.execution import NoPlan
    from domiknows.embodiedAgent.lifecycle import load_checkpoint

    torch.manual_seed(job["seed"])
    device = "cuda" if job["gpu"] is not None else "cpu"
    saved = load_checkpoint("input.pt") if Path("input.pt").exists() else None
    if saved and (
        saved["manifest"] != agent.manifest or saved["joint"] != job["joint"]
    ):
        raise ValueError("Different graph or vocabulary")
    words = (
        saved["words"]
        if saved
        else sorted({w for c, _ in samples for w in c["instruction"].lower().split()})
    )
    size = agent.config["max_tokens"]
    model = torch.nn.Linear(size + len(words), vocab.label_count).to(device)

    def x(c, n):
        return torch.cat(
            [
                torch.eye(size, device=device)[:n],
                torch.tensor(
                    [float(w in c["instruction"].lower().split()) for w in words],
                    device=device,
                ).expand(n, -1),
            ],
            1,
        )

    if job["operation"] == "train":
        optimizer = torch.optim.Adam(model.parameters(), lr=job["lr"])
        if saved:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng"])
            if device == "cuda" and saved.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(saved["cuda_rng"])
        needs_mask = any(s["name"] == "dfa_loss" for s in agent.stages)
        batches = []
        for c, labels in samples:
            with agent.episode(c, c["instruction"]) as ep:
                if not ep.validate(labels).accepted:
                    raise ValueError("Demonstration rejected by selected DFA")
                y = torch.tensor(labels, device=device)
                batch = {"inputs": x(c, len(y)), "labels": y}
                if needs_mask:
                    allowed = torch.zeros(
                        (len(y), vocab.label_count), dtype=torch.bool, device=device
                    )
                    state = ep.policy.start_state
                    for i, label in enumerate(labels):
                        # The loss uses legal immediate successors. Final acceptance is
                        # checked above, without a bounded search over unrelated suffixes.
                        allowed[i, list(ep.policy.allowed_tokens(state))] = True
                        if not allowed[i, label]:
                            raise ValueError(
                                "Selected policy masked a demonstrated action"
                            )
                        state = ep.policy.step(state, label)
                    batch["allowed"] = allowed
                batches.append(batch)
        stages = [
            dict(s, epochs=1)
            for s in agent.stages
            for _ in range(s.get("epochs", job["epochs"]))
        ]

        def data(stage):
            for b in batches:
                if stage["name"] == "reinforcement":
                    with torch.no_grad():
                        choices = torch.distributions.Categorical(
                            logits=model(b["inputs"])
                        ).sample()
                    yield {
                        "inputs": b["inputs"],
                        "labels": choices,
                        "advantage": (choices == b["labels"]).float() * 2 - 1,
                    }
                else:
                    yield b

        for i in range(saved["epoch"] if saved else 0, len(stages)):
            agent.stages = [stages[i]]
            emit("stage", stage=stages[i]["name"], epoch=i, total=len(stages))
            metrics = agent.train(model, optimizer, data)[0]
            filename = f"epoch-{i + 1}.pt"
            torch.save(
                {
                    "manifest": agent.manifest,
                    "joint": job["joint"],
                    "words": words,
                    "epoch": i + 1,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state()
                    if device == "cuda"
                    else None,
                    "optimizer": optimizer.state_dict(),
                    "model": model.state_dict(),
                },
                filename,
            )
            emit(
                "checkpoint",
                stage=metrics["stage"],
                epoch=i + 1,
                total=len(stages),
                loss=metrics["loss"],
                file=filename,
            )
            if Path("pause").exists() and i + 1 < len(stages):
                return "paused"
        return "completed"
    if not saved:
        raise ValueError("Select a trained Studio checkpoint for inference")
    model.load_state_dict(saved["model"])
    model.eval()
    for i, (c, _) in enumerate(samples):
        with torch.no_grad():
            order = iter(model(x(c, size)).argsort(descending=True).tolist())
        with agent.episode(
            c, c["instruction"], rank=lambda *_, labels=order: next(labels)
        ) as ep:
            try:
                labels = list(ep.plan())
            except NoPlan as e:
                emit("prediction", sample=i, accepted=False, reason=str(e))
                continue
            trace = []
            state = ep.policy.start_state
            for label in labels:
                successor = ep.policy.step(state, label)
                trace.append(
                    {
                        "label": label,
                        "token": str(vocab.tokens[label]),
                        "terminal": ep.policy.is_accepting(successor),
                    }
                )
                state = successor
            emit(
                "prediction",
                sample=i,
                trace=trace,
                plan=labels,
                **dataclasses.asdict(ep.validate(labels)),
            )
    return "completed"
