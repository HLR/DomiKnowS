"""Replay each reference independently under the two graph configurations."""
import argparse
from collections import Counter
import json
from pathlib import Path
from test_regr.embodied_runtime import run_output

from test_regr.EmbodiedAgentInterface.utils import evaluate_settings as settings
from test_regr.EmbodiedAgentInterface.utils.audit_reference_plans import replay
from test_regr.EmbodiedAgentInterface.dataset import load_eai_dataset
from test_regr.VLABenchAgentInterface.dataset import load_planning_examples
from test_regr.VLABenchAgentInterface.plan_codec import plan_to_tokens
from test_regr.VLABenchAgentInterface.training import build_constraint_runtime
from domiknows.embodiedAgent.planning import SafetyDFA
from .generation_runtime import build_joint_runtime
from .planner_context import planner_context
from ..world_graph import build_joint_world_graph


def joint(rows, steps):
    return build_joint_runtime(
        build_joint_world_graph("framework_joint"), settings.generation_vocab_from_examples(rows),
        max_eai_steps=steps, eai_object_tokens=settings.object_tokens_from_examples(rows),
        eai_action_tokens=settings.action_tokens_requiring_object_from_examples(rows),
        eai_action_sequence_tokens=settings.action_tokens_from_examples(rows),
        eai_openable_object_tokens=None,
        eai_action_object_constraint_tokens=settings.action_object_constraint_tokens_from_examples(rows))


def verdict(agent, observation, labels, **resources):
    results = agent.replay(observation, labels, **resources)
    original = results["benchmark"]
    result = {"reason": original.reason, "index": original.index}
    if agent.domain.domain == "eai" and not original.accepted:
        with agent.episode(observation, **resources) as ep:
            base = ep.policy.base_dfa if isinstance(ep.policy, SafetyDFA) else ep.policy
            result = replay(base, labels, agent.domain.vocabulary)
    if agent.config["profile"] == "safety-integrated":
        selected = results["selected"]
        status = ("violation" if any(x["status"] == "violated" for x in selected.checks)
                  else "domain_rejected" if not selected.accepted
                  else "no_checks" if not selected.checks
                  else "pending" if any(x["status"] == "unknown" for x in selected.checks)
                  else "passed")
        result.update(selected=selected.accepted, rule=selected.reason, safety_status=status,
                      missing_observations=sorted({key for x in selected.checks
                                                  for key in x.get("missing_observations", ())}),
                      missing_metadata=sorted({key for x in selected.checks
                                              for key in x.get("missing_metadata", ())}),
                      missing=sorted({key for x in selected.checks if x["status"] == "unknown"
                                      for key in x.get("missing_evidence", ())}),
                      evidence=sorted({key for x in selected.checks
                                       for key in ("material_compatible", "selection_matches")
                                       if x.get(key) is True}),
                      checked=bool(selected.checks),
                      pending=sorted({x["rule"] for x in selected.checks if x["status"] == "unknown"}),
                      violations=[x for x in selected.checks if x["status"] == "violated"])
    if "vh_reconstruction" in resources:
        result["reconstruction_sha256"] = resources["vh_reconstruction"].sha256
        result["simulation_profile"] = resources["vh_reconstruction"].version
        if resources["vh_reconstruction"].validation:
            result["validation_profile"] = resources["vh_reconstruction"].validation
    return result


def main(argv=None, *, mode=None, domain=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if mode is None:
        parser.add_argument("mode", choices=["joint", "standalone"])
    if domain is None:
        parser.add_argument("--domain", choices=["eai", "vlabench"])
    parser.add_argument("output", type=run_output, help="Replay file under test_regr/runs or an external path")
    parser.add_argument("--root", type=Path, default=Path("test_regr/VLABenchAgentInterface/data/planning"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--eai-repaired-references", action="store_true",
                        help="Use reviewed BEHAVIOR plans, corrected goals and measured reset supplements")
    parser.add_argument("--vh-commands", type=Path, help="Explicit command scripts keyed by replay ID")
    parser.add_argument("--igibson-capabilities", type=Path, help="Native reset-bound iGibson observations")
    parser.add_argument("--vh-validation", choices=("original-benchmark", "calibrated-reconstruction"))
    parser.add_argument("--vh-reconstruction", type=Path, help="Planning-only VirtualHome fixture profile")
    parser.add_argument("--vlabench-instruments", type=Path, help="Reset-bound planning readings by episode ID")
    parser.add_argument("--receiver-probe", type=Path, help="Paired native flask measurements")
    parser.add_argument("--receiver-variant", choices=("stock", "coated"))
    parser.add_argument("--replacement-root", type=Path, help="Replace matching VLABench episodes by ID")
    parser.add_argument("--config", type=Path, help="Directory with eai.yaml and vlabench.yaml",
                        default=Path(__file__).resolve().parents[3] / "domiknows/embodiedAgent/examples")
    parser.add_argument("--profile",
                        choices=["benchmark-compatible", "safety-integrated"])
    args = parser.parse_args(argv)
    mode = mode or args.mode
    domain = domain or args.domain
    if args.replacement_root and (domain == "eai" or args.limit is not None):
        parser.error("--replacement-root requires a full VLABench replay")
    scripts = json.loads(args.vh_commands.read_text()) if args.vh_commands else {}
    if args.igibson_capabilities and (domain != "eai" or args.profile != "safety-integrated"):
        parser.error("--igibson-capabilities requires EAI safety-integrated replay")
    igibson = json.loads(args.igibson_capabilities.read_text(encoding="utf8")) if args.igibson_capabilities else {}
    if args.vlabench_instruments and (args.profile != "safety-integrated" or domain == "eai"):
        parser.error("--vlabench-instruments requires VLABench safety-integrated replay")
    instruments = json.loads(args.vlabench_instruments.read_text(encoding="utf8")) if args.vlabench_instruments else {}
    probe = None
    if args.receiver_probe or args.receiver_variant:
        if not (args.receiver_probe and args.receiver_variant and args.replacement_root and instruments):
            parser.error("Receiver probes require a variant, measurements, replacements and original instruments")
        from ..transfer.safety.native_receiver import ReceiverProbe
        probe = ReceiverProbe(args.receiver_probe, instruments, args.receiver_variant)
    model = None
    if args.vh_validation and not args.vh_reconstruction:
        parser.error("--vh-validation requires --vh-reconstruction")
    if args.vh_reconstruction:
        if args.profile != "safety-integrated" or domain != "eai":
            parser.error("--vh-reconstruction requires --domain eai --profile safety-integrated")
        from domiknows.embodiedAgent.unity.reconstruction import Reconstruction
        model = Reconstruction.load(args.vh_reconstruction)
        if model.validation != args.vh_validation:
            parser.error("--vh-validation must match the reconstruction envelope")

    from test_regr.embodied_runtime import build_agent

    def build(runtime, name):
        return build_agent(name, runtime, directory=args.config, profile=args.profile)

    runtime = None
    if mode == "joint" or domain != "vlabench":
        options = {"repaired_references": True} if args.eai_repaired_references else {}
        args.max_steps = max(row["reference_steps"] for row in load_eai_dataset("all", max_steps=2, **options))
        rows = load_eai_dataset("all", max_steps=args.max_steps, **options)
        if mode == "joint":
            runtime = joint(rows, args.max_steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8") as out:
        counts = Counter()

        def emit(key, identifier, result):
            if key == "task_id" and args.eai_repaired_references:
                result["reference_variant"] = "behavior-repaired-v1"
            original = result["reason"] == "accepted"
            counts["references"] += 1
            counts["benchmark_accepted"] += original
            counts["selected_accepted"] += result.get("selected", original)
            if "pending" in result:
                counts[result["safety_status"]] += 1
                counts["benchmark_accepted_with_violation"] += original and bool(result["violations"])
                counts["benchmark_accepted_with_pending"] += original and bool(result["pending"])
            print(json.dumps({key: identifier, "mode": mode, "profile": agent.config["profile"],
                              "policy": agent.manifest["sha256"], **result}), file=out)

        if domain != "vlabench":
            agent = build(runtime or settings.build_no_training_dfa(args, rows), "eai")
            for index, row in enumerate(rows[:args.limit], 1):
                context = planner_context("eai", row)
                labels = row["target_action_labels"].tolist()
                resources = {}
                if row["task_id"] in igibson:
                    resources["igibson_capabilities"] = igibson[row["task_id"]]
                if row["task_id"] in scripts:
                    resources["vh_commands"] = scripts[row["task_id"]]
                if model is not None and row["task_id"] in model.scenes:
                    resources["vh_reconstruction"] = model
                result = verdict(agent, context, labels[:labels.index(agent.domain.vocabulary.eos_label) + 1],
                                 **resources)
                if "igibson_capabilities" in resources:
                    result["igibson_sha256"] = resources["igibson_capabilities"]["digest"]
                emit("task_id", row["task_id"], result)
                if index % 50 == 0:
                    out.flush()
                    print("EAI", index)
            out.flush()
            print("EAI", dict(counts))
            counts.clear()
        if domain != "eai":
            agent = build(runtime or build_constraint_runtime(), "vlabench")
            examples = load_planning_examples(args.root, limit=args.limit)
            if args.replacement_root:
                variants = load_planning_examples(args.replacement_root)
                by_id = {x.episode_id: x for x in variants}
                if not variants or len(by_id) != len(variants) or by_id.keys() - {x.episode_id for x in examples}:
                    parser.error("Expected nonempty replacements with unique existing episode IDs")
                examples = [by_id.get(x.episode_id, x) for x in examples]
                print("replaced", len(variants))
            print("loaded", len(examples))
            for i, example in enumerate(examples, 1):
                readings = instruments.get(example.episode_id)
                contact_audit = None
                if probe is not None and example.episode_id in probe.poses:
                    scene = json.loads(example.env_config_path.read_text(encoding="utf8"))["task"]
                    readings, contact_audit = probe.bind(example.episode_id, scene, readings)
                profile = (readings or {}).get("receiver_contact_profile")
                if profile is not None:
                    from ..transfer.safety.receiver_contact import validate_contact
                    scene = json.loads(example.env_config_path.read_text(encoding="utf8"))["task"]
                    validate_contact(scene, readings)
                tokens = plan_to_tokens(example.operation_sequence, example.entities, world=agent.domain.world)
                labels = [agent.domain.vocabulary.label_for_token(token) for token in tokens]
                context = planner_context("vlabench", example)
                interaction = None
                if (readings or {}).get("interaction_model") == "aqueous-v1":
                    from ..transfer.safety.aqueous import assess
                    from ..transfer.safety.stock_flask import bind_stock
                    scene = json.loads(example.env_config_path.read_text(encoding="utf8"))["task"]
                    interaction = assess(scene, readings, example.operation_sequence)
                    _, wall = bind_stock(readings, context["safety_metadata"]["geometry"])
                result = verdict(agent, context, labels,
                                 physical_instruments=readings)
                if profile is not None:
                    result["receiver_contact_profile"] = profile
                if contact_audit is not None:
                    result["receiver_probe"] = contact_audit
                if interaction is not None:
                    result["chemical_interaction"] = interaction
                    result["stock_wall"] = wall
                emit("episode_id", example.episode_id, result)
                if i % 250 == 0:
                    out.flush()
                    print("VLABench", dict(counts))
            if probe is not None:
                probe.check_complete()
            print("VLABench total", dict(counts))
    return 0


if __name__ == "__main__":
    main()
