from contextlib import contextmanager, nullcontext
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from ..generalization.executor_policy import EXECUTOR, bind_plan_policy
from ..test.test_constrained_stage2 import eai_world, sample
from ..test.test_stage1_dfa_loss import joint_fixture
from ..utils import observed_eai
from ..utils.structured_inference import StructuredPlanCandidate, select_candidate_with_ilp
from .fresh_metadata.checkpoint import FORMAT, load_planner_snapshot
from .batch_gradients import BatchGradientManager
from .protocol import freeze, sha
from .source_stage2 import SOURCE_PROFILE
from .source_stage2_es import Population
from .source_stage2_paper_es import PaperES, PlannerWeights, candidate_rewards
from .source_stage2_pilot import matched_schedule, pair_coverage, verified_progress
from .source_stage2_reward import verified_lift_reward
from .source_stage2_rollout import HORIZON, PROTOCOL, TASKS, calibration_records, verify_manifest
from .target_rl import advantages


def test_observed_eai_ignores_task_name_reference_and_goal_override(eai_world):
    row = sample("inside(apple.1, fridge)", init="(open fridge) (containers fridge)")
    row["natural_language_description"] = "Put the first apple in the fridge."
    before, goal = observed_eai.input_and_goal(row, eai_world)
    after, other_goal = observed_eai.input_and_goal({
        **row, "causal_prompt_text": "Target apple_2", "goal": "inside(apple.2, fridge)",
        "task_name": "Choose the second apple", "target_action_tokens": ["grab", "apple_2"],
        "generation_entity_types": ("reference_only",), "task_target_container": "cabinet",
        "transition_model": row["transition_model"].replace("(:goal (inside apple_2 fridge))",
                                                            "(:goal (inside apple_2 cabinet))"),
    }, eai_world)
    assert before == after
    assert before["instruction"] == row["natural_language_description"]
    assert goal == other_goal


def test_verified_progress_distinguishes_wrong_instance_and_destination(eai_world):
    from ..test.test_constrained_stage2 import score

    row = sample("inside(apple.1, fridge) and inside(apple.2, cabinet)",
                 init="(open fridge) (open cabinet) (containers fridge) (containers cabinet)")
    initial = score(row, [], eai_world)["recall"]

    def reward(*tokens):
        outcome = score(row, tokens, eai_world)
        return verified_progress({**outcome, "success": outcome["is_success"], "initial_recall": initial})

    assert reward("grab", "apple_1", "putback", "fridge") == 0.
    assert reward("grab", "apple_1", "putin", "fridge") == .125
    assert reward("grab", "apple_2", "putin", "fridge") == 0.
    assert reward("grab", "apple_1", "putin", "cabinet") == 0.
    assert reward("grab", "apple_1", "putin", "fridge",
                  "grab", "apple_2", "putin", "cabinet") == 1.
    assert verified_progress({"success": False, "recall": .5, "initial_recall": .5}) == 0.
    assert verified_progress({"success": True, "execution_error": "invalid_action"}) == 0.


def test_probe_reports_progress_signal_separately_from_binary_success():
    population = Population.from_budget(2, 42, "eai")
    records = [
        {"episode_id": "reset", "es_candidate": i, "input_hash": "same", "success": False,
         "generation_error": None, "labels": [i], "verified_progress_reward": .125 * (1 - i)}
        for i in range(2)
    ]
    result = pair_coverage(records, population, plan_key="labels", progress=True)
    assert result["informative_pairs"] == 0
    assert result["pair_details"] == [{"changed_plans": 1, "different_success": 0, "success_count_delta": 0,
                                       "different_progress_reward": 1, "tied_success_with_different_progress": 1,
                                       "progress_reward_sum_delta": .125}]
    assert advantages(records) == [0., 0.]
    assert advantages(records, reward_key="verified_progress_reward") == [.0625, -.0625]
    assert advantages(records, reward_key="verified_progress_reward", leave_one_out=True) == [.125, -.125]
    assert advantages([{"episode_id": "one", "success": r} for r in (1, 0, 0, 0)],
                      leave_one_out=True) == pytest.approx([1., -1/3, -1/3, -1/3])


def test_verified_vla_lift_uses_correct_source_and_physical_trace_only():
    def reward(operations, *, success=False):
        return verified_lift_reward({"success": success,
                                     "native": {"trace": {"requested": "apple", "operations": operations}}})

    lifted = {"skill": "pick", "subject": "apple", "closed_contact": True, "held_lift": True}
    assert reward([lifted]) == .25
    assert reward([{**lifted, "subject": "pear"}]) == 0.
    assert reward([{**lifted, "held_lift": False}]) == 0.
    wrong_destination = {"skill": "insert", "subject": "apple", "arguments": {"target_container_name": "wrong"}}
    assert reward([wrong_destination]) == 0.
    assert reward([lifted, wrong_destination]) == .25  # only the prior observed lift
    assert reward([lifted, {**lifted, "subject": "pear"}]) == 0.
    assert reward([], success=True) == 1.


def test_gradient_components_recombine_exactly_and_report_conflict():
    model = torch.nn.Linear(2, 1, bias=False)
    (weight,) = model.parameters()
    manager = BatchGradientManager(model)
    with manager.step_context():
        manager.capture("eai/reward", 2 * weight[0, 0], retain_graph=True)
        manager.capture("eai/kl", 2 * weight[0, 1])
        manager.capture("vlabench/replay", -3 * weight[0, 0])
        actual, evidence = manager.resolve_with_components([weight])
    with manager.step_context():
        manager.capture("eai", 2 * weight.sum())
        manager.capture("vlabench", -3 * weight[0, 0])
        expected = manager.resolve_gradients(method="pcgrad")
    torch.testing.assert_close(actual[0], expected[0])
    row = evidence["components"]["eai/reward"]
    assert row["before_pcgrad"]["shared"] == 2.
    assert row["marginal_after_pcgrad"]["shared"] != row["before_pcgrad"]["shared"]


def test_stage2_replays_drifting_pack_one_prefix_at_a_time(monkeypatch):
    from ..utils.policy_reference import PolicyReplay
    from . import source_stage2 as stage

    model = torch.nn.Linear(1, 2, bias=False)
    manager = BatchGradientManager(model)
    labels = [0, 0]
    supports = ((0, 1),) * 2
    frozen_logits = torch.tensor([-0.4, -1.1]).log_softmax(0)
    frozen = PolicyReplay(frozen_logits[0] * 2, (frozen_logits,) * 2, supports)

    def replay_steps(*args, prefixwise, **kwargs):
        assert prefixwise
        for value in (1., 2.):
            distribution = model(torch.tensor([value])).log_softmax(0)
            yield distribution[0], distribution, torch.tensor([0, 1])

    model.replay_policy_steps = replay_steps
    packed = PolicyReplay(torch.tensor(-7.), (), supports, (torch.tensor(-3.), torch.tensor(-4.)))
    monkeypatch.setattr(stage, "replay_policy_pair", lambda *a, **k: (packed, frozen))
    policy = SimpleNamespace(allowed_tokens=lambda *a, **k: [0, 1])
    with torch.no_grad():
        collected = [{"label": 0, "allowed": [0, 1], "logprob": float(p) - .02}
                     for p, _, _ in replay_steps(prefixwise=True)]
    traces = [({"episode_id": "scene", "draw": n, "labels": labels, "collection_policy": collected,
                "generation_error": None, "success": n == 0}, {}, policy) for n in range(2)]
    with manager.step_context():
        evidence = stage.capture_policy(manager, model, SimpleNamespace(max_eai_steps=2), None,
                                        "eai", traces, [row for row, _, _ in traces])
        assert {row["replay_path"] for row in evidence["collection_replay"]} == {"prefix"}
        assert evidence["nonzero_advantages"] == 2
        assert evidence["collection_replay"][0]["importance_ratio"] == pytest.approx(1.0408108)
        assert "eai/prefix_reward" not in manager._recorded_gradients
        (reward_gradient,) = manager._recorded_gradients["eai/reward"]
        torch.testing.assert_close(reward_gradient, torch.zeros_like(reward_gradient))

    # A support mismatch or a still-drifting prefix must fail before a step.
    before = model.weight.detach().clone()
    collected[0]["logprob"] -= 1.
    with pytest.raises(ValueError, match="score drift"), manager.step_context():
        stage.capture_policy(manager, model, SimpleNamespace(max_eai_steps=2), None,
                             "eai", traces, [row for row, _, _ in traces])
    assert torch.equal(model.weight, before)
    assert not manager._recorded_gradients


def test_matched_schedule_is_frozen_independently_of_optimizer():
    import random

    def batches(rows, anchors, rng):
        return [(rng.sample(rows, 2), anchors) for _ in range(3)]

    def schedule(unique_eai=False):
        return matched_schedule(list(range(5)), ["anchor"], list(range(20)), random.Random(42),
                                generations=2, schedule_batches=batches, unique_eai=unique_eai)

    assert schedule() == schedule()
    assert [len(generation) for generation in schedule()] == [3, 3]
    assert all(len({key for key, _ in items}) == len(batch) for generation in schedule()
               for batch, _, items in generation)
    assert all(len({key for _, _, items in generation for key, _ in items}) == 6
               for generation in schedule(unique_eai=True))


def test_scaleup_continues_only_for_paired_native_gain_with_eai_retention():
    from .source_stage2_pilot import continuation

    def result(net_gain=1, eai=52, qualified=True):
        return {"reports": {"reinforce": {"qualified": qualified, "eai": {"after": {"successes": eai}}},
                            "replay": {"eai": {"after": {"successes": 52}}}},
                "reinforce_minus_replay": {"vlabench": {"gains": 1 + net_gain, "losses": 1}}}

    assert continuation(result()) == {"continue": True, "reasons": []}
    assert continuation(result(net_gain=0, eai=51, qualified=False)) == {
        "continue": False,
        "reasons": ["reinforce_source_qualification", "no_net_native_gain_over_replay", "eai_success_below_replay"],
    }


def test_scaleup_epoch_gate_is_shared_and_bound_to_both_epoch_reports(tmp_path):
    from .protocol import read
    from .source_stage2 import MATCHED_RECIPE
    from .source_stage2_pilot import campaign_gate

    eai = {"episode_id": "eai/validation/000", "input_hash": "eai", "labels": [1], "success": True}
    vla = {"episode_id": "vlabench/task/validation-000", "input_hash": "vla", "policy_hash": "dfa",
           "labels": [1], "success": False, "generation_error": None,
           "native": {"success": False, "termination_reason": "completed"}}
    for arm in ("reinforce", "replay"):
        root = tmp_path / arm
        epoch = root / "generation_1"
        freeze(root / "settings.json", {"optimizer_mode": arm, "matched_recipe": MATCHED_RECIPE})
        freeze(root / "schedule.json", [{"generation": 1, "batch": 0}, {"generation": 2, "batch": 0}])
        freeze(epoch / "step_0/update.json", {"shared_update": {"finite": True}})
        freeze(root / "baseline/eai.json", [eai])
        freeze(root / "baseline/native/scores.json", [vla])
        freeze(epoch / "validation/eai.json", [eai])
        success = arm == "reinforce"
        freeze(epoch / "validation/native/scores.json",
               [{**vla, "success": success, "native": {**vla["native"], "success": success}}])
        checkpoint = epoch / "planner.pt"
        checkpoint.write_bytes(arm.encode())
        freeze(epoch / "report.json", {"optimizer_mode": arm, "qualified": True,
                                      "checkpoint": str(checkpoint), "checkpoint_sha256": sha(checkpoint),
                                      "eai": {"after": {"successes": 1}}})
    decision = campaign_gate(tmp_path, "reinforce")
    assert decision["continue"]
    assert campaign_gate(tmp_path, "replay") == decision
    comparison = read(tmp_path / "epoch_1_comparison.json")
    assert comparison["optimizer_steps_per_arm"] == 1
    assert comparison["reinforce_minus_replay"]["vlabench"]["gains"] == 1
    (tmp_path / "replay/generation_1/report.json").write_text("{}")
    with pytest.raises(ValueError, match="different epoch-1 reports"):
        campaign_gate(tmp_path, "replay")


def test_scaleup_reuses_qualified_executor_and_rejects_invalid_new_controls(tmp_path, monkeypatch):
    from . import source_stage2_scaleup as scaler

    monkeypatch.setattr(scaler, "SCENES_PER_TASK", 1)
    monkeypatch.setattr(scaler.native, "TASKS", ("a", "b"))
    monkeypatch.setattr(scaler.native, "verify_manifest", lambda manifest: manifest["episodes"])
    monkeypatch.setattr(scaler, "fingerprints", lambda row: {("scene", row["scene_sha256"])})
    previous = tmp_path / "previous.json"
    freeze(previous, {"executor_sha256": "same", "episodes": [{"scene_sha256": "pilot"}]})
    rows = [{"episode_id": f"{task}/{split}", "task": task, "split": split, "scene_sha256": f"{task}/{split}"}
            for split in scaler.SPLITS for task in scaler.native.TASKS]
    proof = tmp_path / "proof.json"
    audit = {"executor_sha256": "same", "excluded_pilot_sha256": sha(previous),
             "attempts": [{"accepted": True, "episode": row, "correct": {"success": True},
                           "wrong_source": {"success": False}} for row in rows]}
    freeze(proof, audit)
    manifest = {"protocol": scaler.PROTOCOL, "horizon": scaler.native.HORIZON, "scenes_per_task": 1,
                "executor_sha256": "same", "excluded_pilot": str(previous), "excluded_pilot_sha256": sha(previous),
                "episodes": rows, "qualification": str(proof), "qualification_sha256": sha(proof)}
    assert scaler.verify_manifest(manifest) == rows
    with pytest.raises(ValueError, match="overlap"):
        scaler.verify_manifest({**manifest, "episodes": [{**rows[0], "scene_sha256": "pilot"}, *rows[1:]]})
    audit["attempts"][0]["wrong_source"]["success"] = True
    bad = tmp_path / "bad-proof.json"
    freeze(bad, audit)
    with pytest.raises(ValueError, match="independent correct"):
        scaler.verify_manifest({**manifest, "qualification": str(bad), "qualification_sha256": sha(bad)})


def test_source_scaleup_resumes_verified_cases_and_records_unstable_reset(tmp_path, monkeypatch):
    from contextlib import contextmanager
    import sys
    from types import SimpleNamespace
    from . import source_stage2_scaleup as scaler
    from .protocol import digest, read

    class PhysicsError(RuntimeError):
        pass

    def seed(case):
        return int(digest([scaler.PROTOCOL, 42, f"vlabench/flower/scaleup-{case}"])[:8], 16)

    fail = {seed("validation-000"): RuntimeError("interrupted")}
    resets = []

    @contextmanager
    def scene(_task, reset):
        resets.append(reset)
        if reset in fail:
            raise fail[reset]
        yield reset

    monkeypatch.setitem(sys.modules, "dm_control.rl.control", SimpleNamespace(PhysicsError=PhysicsError))
    monkeypatch.setattr(scaler, "SCENES_PER_TASK", 1)
    monkeypatch.setattr(scaler.native, "TASKS", ("flower",))
    monkeypatch.setattr(scaler.native, "verify_manifest", lambda manifest: manifest["episodes"])
    monkeypatch.setattr(scaler.native, "executor_fingerprint", lambda: "executor")
    monkeypatch.setattr(scaler.native, "scene", scene)
    monkeypatch.setattr(scaler.native, "observation", lambda reset: ({"entities": ["a", "b"]}, [str(reset).encode()]))
    monkeypatch.setattr(scaler.native, "fingerprint", str)
    monkeypatch.setattr(scaler.native, "controls", lambda *_: (True, False))
    monkeypatch.setattr(scaler.native, "control", lambda _, correct: {"success": correct})
    previous = tmp_path / "previous.json"
    freeze(previous, {"executor_sha256": "executor", "episodes": []})
    output = tmp_path / "source"
    with pytest.raises(RuntimeError, match="interrupted"):
        scaler.prepare(output, previous, 42)
    training = output / "vlabench/flower/scaleup-training-000/control.json"
    training_hash = sha(training)
    fail[seed("validation-000")] = PhysicsError("mjWARN_BADQACC")
    resets.clear()
    scaler.prepare(output, previous, 42, resume=True)

    assert resets == [seed("validation-000"), seed("validation-001")]
    assert sha(training) == training_hash
    manifest = read(output / "manifest.json")
    assert [row["seed"] for row in scaler.verify_manifest(manifest)] == [seed("training-000"), seed("validation-001")]
    rejected = read(output / "qualification.json")["attempts"][1]
    assert (rejected["accepted"], rejected["reason"], rejected["phase"], rejected["error"]) == (
        False, "simulator_physics_error", "initial_scene", "mjWARN_BADQACC")
    with pytest.raises(ValueError, match="resume fingerprint differs"):
        scaler.prepare(output, previous, 43, resume=True)
    (training.parent / "view0.png").write_bytes(b"altered")
    with pytest.raises(ValueError, match="image hash differs"):
        scaler.prepare(output, previous, 42, resume=True)


def test_stage2_reward_protocol_is_stable_on_resume():
    assert observed_eai.reward_protocol("auto", {"stage": "stage1"}) == observed_eai.OBSERVED
    assert observed_eai.reward_protocol("auto", {"stage": "stage2"}) == observed_eai.LEGACY
    with pytest.raises(ValueError, match="differs"):
        observed_eai.reward_protocol(observed_eai.OBSERVED, {"stage": "stage2"})


def test_ilp_does_not_use_evaluation_outcomes_and_has_no_illegal_fallback():
    def solver(probabilities, eligible, _):
        return max(eligible, key=probabilities.__getitem__), "optimal"

    candidate = StructuredPlanCandidate((1,), -.1, (), True, True, True, 1.0, goal_success=False)
    second = replace(candidate, labels=(2,), log_probability=-.2, goal_success=True)
    assert select_candidate_with_ilp([candidate, second], "eai", solver=solver).selected.labels == (1,)
    infeasible = select_candidate_with_ilp([replace(candidate, dfa_valid=False)], "eai", solver=solver)
    assert infeasible.solver_status == "infeasible"
    assert not infeasible.selected.hard_valid and infeasible.selected.labels == ()


def test_source_capability_uses_compiled_policy_and_keeps_two_legal_sources(joint_fixture):
    _, runtime = joint_fixture
    vocabulary = runtime.vlabench_vocabulary
    policy = bind_plan_policy(EXECUTOR, vocabulary, 12, {"entity_table": ["a", "b"]}, SOURCE_PROFILE)
    def accepts(*tokens):
        return policy.accepts([vocabulary.label_for_token(x) for x in (*tokens, vocabulary.eos_token)])

    for entity in ("obj:0", "obj:1"):
        assert accepts("skill:pick", "arg:target_entity_name", entity)
    assert not accepts("skill:pour", "arg:target_container_name", "obj:1")
    assert not accepts("skill:place", "arg:target_container_name", "obj:1")
    assert accepts("skill:pick", "arg:target_entity_name", "obj:0", "skill:pour",
                   "arg:target_container_name", "obj:1")


def test_epoch6_loader_rejects_lineage_and_preserves_frozen_base(tmp_path):
    planner = torch.nn.Module()
    planner.base = torch.nn.Linear(1, 1).requires_grad_(False)
    planner.lora_weight = torch.nn.Parameter(torch.zeros(1))
    planner.label_heads = torch.nn.ModuleDict({"eai": torch.nn.Linear(1, 1)})
    weights = {name: torch.ones_like(param) for name, param in planner.named_parameters()
               if not name.startswith("base.")}
    path = tmp_path / "epoch6.pt"
    record = {"path": path, "settings_sha256": "lineage", "epoch": 6}
    torch.save({"format": FORMAT, "settings_sha256": "lineage", "epoch": 6, "planner": weights}, path)
    record["sha256"] = sha(path)
    before = planner.base.weight.detach().clone()
    load_planner_snapshot(planner, record)
    assert torch.equal(planner.base.weight, before)
    assert not planner.base.weight.requires_grad
    assert torch.equal(planner.lora_weight, torch.ones(1))
    with pytest.raises(ValueError, match="lineage"):
        load_planner_snapshot(planner, {**record, "epoch": 5})


def test_source_qualification_rejects_same_scene_and_wrong_source_success(tmp_path):
    rows = []
    controls = []
    for split in ("calibration", "training", "validation"):
        for task in TASKS:
            index = len(rows)
            inputs = tmp_path / f"prompt-{index}.json"
            image = tmp_path / f"image-{index}.png"
            image.write_bytes(bytes([index]))
            freeze(inputs, {"instruction": "Pick the red object.", "entities": ["a", "b"], "images": [str(image)]})
            rows.append({"episode_id": f"{task}/{index}", "task": task, "split": split, "seed": index,
                         "scene_sha256": str(index), "generation_input": str(inputs),
                         "files": {str(path): sha(path) for path in (inputs, image)}})
            if split == "calibration":
                controls.append({"episode_id": rows[-1]["episode_id"], "correct": {"success": True},
                                 "wrong_source": {"success": False}})
    proof = tmp_path / "qualification.json"
    freeze(proof, {"passed": True, "executor_sha256": "executor", "controls": controls})
    manifest = {"protocol": PROTOCOL, "horizon": HORIZON, "executor_sha256": "executor", "episodes": rows,
                "qualification": str(proof), "qualification_sha256": sha(proof)}
    assert verify_manifest(manifest) == rows
    duplicated = [*rows[:-1], {**rows[-1], "scene_sha256": rows[0]["scene_sha256"]}]
    with pytest.raises(ValueError, match="scene_sha256"):
        verify_manifest({**manifest, "episodes": duplicated})
    controls[0]["wrong_source"]["success"] = True
    changed = tmp_path / "bad-qualification.json"
    freeze(changed, {"passed": True, "executor_sha256": "executor", "controls": controls})
    with pytest.raises(ValueError, match="failed correct-plan"):
        verify_manifest({**manifest, "qualification": str(changed), "qualification_sha256": sha(changed)})


def test_archived_calibration_requires_replayed_controls_for_every_task(tmp_path):
    path = tmp_path / "calibration.jsonl"
    rows = [{"task": task, "seed": i, "native_success": True, "replay_success": True}
            for i, task in enumerate(TASKS)]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert set(calibration_records(path, 1)) == set(TASKS)
    rows[0]["replay_success"] = False
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with pytest.raises(ValueError, match="calibration task and replay"):
        calibration_records(path, 1)


def test_mirrored_es_estimate_uses_native_success_and_restores_center():
    model = torch.nn.Linear(1, 1, bias=False)
    parameter = model.weight
    base = parameter.detach().clone()
    population = Population.from_budget(4, 42, "vla")
    before_rng = torch.random.get_rng_state()
    draws = population.collect([parameter], .01, lambda i: (i, parameter.item(), torch.rand(()).item()))
    assert torch.equal(parameter, base)
    assert torch.equal(torch.random.get_rng_state(), before_rng)
    for positive, negative in zip(draws[::2], draws[1::2], strict=True):
        assert positive[2] == negative[2]
        assert (positive[1] + negative[1]) / 2 == pytest.approx(base.item(), abs=1e-7)
    records = [{"episode_id": "task/reset", "es_candidate": candidate, "input_hash": "same", "policy_hash": "same",
                "success": candidate == 0} for candidate in range(4)]
    metrics = population.reward_differences(records)
    assert metrics["informative_pairs"] == 1
    assert metrics["pair_success_differences"] == [1, 0]
    manager = BatchGradientManager(model)
    with manager.step_context():
        population.capture_reward(manager, "vlabench", [parameter], .01, metrics)
        (gradient,) = manager.resolve_gradients()
        epsilon = (draws[0][1] - draws[1][1]) / .02
        assert gradient.item() == pytest.approx(-epsilon / .04, abs=1e-4)
    records[1]["policy_hash"] = "changed"
    with pytest.raises(ValueError, match="identical reset inputs and constraints"):
        population.reward_differences(records)


def test_paper_es_independent_population_direct_update_and_exact_restoration():
    toy = torch.nn.Module()
    toy.model = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    toy.label_heads = torch.nn.Linear(2, 2).requires_grad_(False)
    weights = PlannerWeights(toy, "full")
    recipe = PaperES(population=3, sigma=.1, alpha=.02)
    seeds = recipe.seeds(1, 42)
    assert len(set(seeds)) == 3 and seeds != recipe.seeds(2, 42)
    parameter = toy.model.weight
    center = parameter.detach().clone()
    noise = [weights.noise(s, "model.weight", parameter) for s in seeds]
    assert not torch.equal(noise[0], -noise[1])
    with weights.candidates(recipe.sigma) as perturb:
        for i, seed_value in enumerate(seeds):
            with perturb(seed_value):
                torch.testing.assert_close(parameter, (center + recipe.sigma * noise[i]).bfloat16())
            assert torch.equal(parameter, center)
        with pytest.raises(RuntimeError, match="worker failure"):
            with perturb(seeds[0]):
                raise RuntimeError("worker failure")
        assert torch.equal(parameter, center)
    z, _, std = recipe.normalize([0., .25, 1.])
    assert std > 0 and sum(z) == pytest.approx(0.)
    assert sum(v * v for v in z) / len(z) == pytest.approx(1.)
    assert weights.apply(seeds, z, recipe.alpha)
    expected = center + sum(n * (zi * recipe.alpha / len(seeds)) for n, zi in zip(noise, z, strict=True))
    torch.testing.assert_close(parameter, expected.bfloat16())
    before = parameter.detach().clone()
    tied, _, std = recipe.normalize([.25] * 3)
    assert std == 0. and not weights.apply(seeds, tied, recipe.alpha)
    assert torch.equal(parameter, before) and parameter.grad is None


def test_paper_es_rewards_require_matched_observations_and_complete_population():
    rows = [{"episode_id": "case", "es_candidate": candidate, "input_hash": "input", "policy_hash": "rules",
             "success": candidate == 1} for candidate in range(3)]
    assert candidate_rewards(rows, 3, ["case"]) == [0., 1., 0.]
    with pytest.raises(ValueError, match="missing scored episodes"):
        candidate_rewards(rows[:-1], 3, ["case"])
    rows[0]["policy_hash"] = "different"
    with pytest.raises(ValueError, match="different observations or constraints"):
        candidate_rewards(rows, 3, ["case"])


def test_expanded_es_epoch_covers_every_scene_with_unique_eai():
    import random
    from .source_stage2_paper_es import epoch_batches, variable_success_cases

    training = [{"task": task, "episode_id": f"{task}/{state}"} for task in "abcd" for state in range(12)]
    rng = random.Random(42)
    for _ in range(3):
        batches = epoch_batches(training, 352, rng, unique_eai=True)
        assert len(batches) == 12
        assert sorted(i for indices, _ in batches for i in indices) == list(range(48))
        assert len({i for _, indices in batches for i in indices}) == 48
        assert all({training[i]["task"] for i in batch} == set("abcd") for batch, _ in batches)
    assert variable_success_cases([{"episode_id": scene, "success": solved}
                                   for scene, solved in (("a", True), ("a", False), ("b", False), ("b", False))]) == ["a"]
    with pytest.raises(ValueError, match="balanced"):
        epoch_batches(training[:-1], 352, rng, unique_eai=True)


def test_scaleup_execution_physics_error_keeps_denominator_but_reset_failure_stops(monkeypatch):
    from contextlib import nullcontext
    import sys
    from types import SimpleNamespace
    from . import source_stage2_scaleup as scaler

    class PhysicsError(RuntimeError):
        pass

    def unstable(*_):
        raise PhysicsError("unstable")

    monkeypatch.setitem(sys.modules, "dm_control.rl.control", SimpleNamespace(PhysicsError=PhysicsError))
    monkeypatch.setattr(scaler.native, "scene", lambda *_: nullcontext(object()))
    monkeypatch.setattr(scaler.native, "verify_reset", lambda *_: None)
    monkeypatch.setattr(scaler.native, "execute", unstable)
    row = {"task": "flower", "seed": 1}
    assert scaler.execute_rollout(row, []) == {
        "success": False, "steps": None, "termination_reason": "simulator_physics_error",
        "trace": {"error": "unstable"},
    }
    monkeypatch.setattr(scaler.native, "verify_reset", unstable)
    with pytest.raises(PhysicsError, match="unstable"):
        scaler.execute_rollout(row, [])


def test_joint_controller_demonstration_context_tracks_operation_boundaries():
    from .source_stage2_controller import trace_contexts
    from test_regr.VLABenchAgentInterface.world_domain import controller_plan_context

    operations = [{"skill": "pick", "start_step": 0}, {"skill": "place", "start_step": 3}]
    plan = [{"name": row["skill"]} for row in operations]
    first, second = (controller_plan_context(plan, index) for index in range(2))
    assert trace_contexts(operations, 5).tolist() == [list(first)] * 3 + [list(second)] * 2
    with pytest.raises(ValueError, match="do not cover"):
        trace_contexts(operations, 3)


def test_joint_warmup_chunk_catches_up_and_avoids_euler_branch_jumps():
    import numpy as np
    from .source_stage2_joint import bounded_teacher_actions, wrapped_angles
    from test_regr.VLABenchAgentInterface.simulation.environment import euler_to_quaternion

    state = np.array([0., 0., 0., .1, np.pi / 2 - .01, .2, 1.])
    across_pitch = np.array([.1, np.pi / 2 + .01, .2])
    canonical = wrapped_angles(np.array([across_pitch[0] + np.pi, np.pi - across_pitch[1],
                                        across_pitch[2] + np.pi]))
    targets = np.tile(np.r_[.1, 0., 0., canonical, 0.], (4, 1))
    scale = np.array([.02] * 3 + [.1] * 3)
    result = bounded_teacher_actions(state, targets, scale)
    assert result[:, 0].tolist() == pytest.approx([.02, .04, .06, .08])
    assert (result[:, 6] == 0).all()
    assert np.allclose(result[:, 3:6], across_pitch)
    a = euler_to_quaternion(*canonical)
    b = euler_to_quaternion(*result[0, 3:6])
    assert abs(np.dot(a, b)) == pytest.approx(1.)
    assert np.all(abs(wrapped_angles(np.diff(np.r_[state[None, 3:6], result[:, 3:6]], axis=0))) <= .100001)


def test_deterministic_preflight_does_not_change_ppo_sampling():
    from .source_stage2_joint import deterministic_controller
    from test_regr.VLABenchAgentInterface.simulation.controller import MultiViewController, TinyImageEncoder

    controller = MultiViewController(TinyImageEncoder(8), hidden_dim=16, action_horizon=2).eval()
    inputs = (torch.zeros(1, 2, 1, 3, 16, 16), torch.zeros(1, 2, 7), torch.zeros(1, dtype=torch.long))
    rng = torch.get_rng_state()
    mean = controller.predict_action_chunk(*inputs)
    with deterministic_controller(controller):
        actions, logprob, _, _ = controller.sample_action_chunk(*inputs)
        assert torch.equal(actions, mean)
        assert torch.isfinite(logprob).all()
    assert torch.equal(torch.get_rng_state(), rng)
    controller.sample_action_chunk(*inputs)
    assert not torch.equal(torch.get_rng_state(), rng)


def test_full_joint_update_evidence_excludes_ppo_rollbacks_and_critic_only_changes():
    from .source_stage2_joint import update_evidence

    shared = {"shared_parameters_changed": True, "finite": True}
    attempts = [
        {"actor_update_attempted": True, "parameters_changed": True, "rolled_back": False},
        {"actor_update_attempted": True, "parameters_changed": True, "rolled_back": True},
        {"actor_update_attempted": False, "parameters_changed": True, "rolled_back": False},
    ]
    evidence = update_evidence([
        {"eai": [{"planner_update": shared}], "vlabench": {"planner_update": shared, "controller_update": update}}
        for update in attempts
    ])
    assert evidence == {"eai_shared_planner_updates": 3, "vlabench_shared_planner_updates": 3,
                        "ppo_actor_updates_attempted": 2, "ppo_actor_updates_retained": 1,
                        "nonfinite_planner_updates": 0}


def test_full_joint_reset_verifies_after_nested_composer_reset(monkeypatch):
    from . import source_stage2_joint as runner

    class Environment:
        calls = 0

        def reset(self):
            self.calls += 1
            if self.calls == 1:
                self.reset()
            return "settled"

    env = Environment()
    row = {"task": "flower", "seed": 1}
    checks = []
    monkeypatch.setattr(runner, "reset_seed", lambda _: None)
    monkeypatch.setattr(runner, "create_environment", lambda *_, **__: env)
    monkeypatch.setattr(runner.native, "verify_reset", lambda environment, case: checks.append((environment.calls, case)))
    assert runner.frozen_factory([row])("flower", 1).reset() == "settled"
    assert checks == [(2, row)]


def test_paper_es_adapter_scope_excludes_pretrained_weights():
    toy = torch.nn.Module()
    toy.model = torch.nn.Linear(2, 2).requires_grad_(False)
    toy.model.lora_a = torch.nn.Parameter(torch.zeros(2))
    toy.label_heads = torch.nn.Linear(1, 1)
    weights = PlannerWeights(toy, "adapters")
    assert {name for name, _ in weights.tensors} == {"model.lora_a", "label_heads.weight", "label_heads.bias"}


def test_paper_es_dense_checkpoint_preserves_frozen_base_and_checks_lineage(tmp_path, monkeypatch):
    from . import source_stage2_paper_es as runner

    def model():
        planner = torch.nn.Module()
        planner.model = torch.nn.Linear(2, 2).requires_grad_(False)
        planner.label_heads = torch.nn.Linear(2, 1).requires_grad_(False)
        planner.vocabulary = lambda _: SimpleNamespace(tokens=["<eos>"])
        return planner

    planner = model()
    other = model()
    checkpoint = tmp_path / "dense.pt"
    initialization = {"sha256": "e6"}
    runner.save_center(checkpoint, planner, None, PaperES(), 1, "settings",
                       {"initial_checkpoint_sha256": initialization["sha256"]})
    monkeypatch.setattr(runner, "load_center", lambda *args: other)
    loaded = runner.load_dense_checkpoint(checkpoint, {}, initialization, None, "settings", "cpu")
    for name, expected in planner.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], expected)
    with pytest.raises(ValueError, match="lineage differs"):
        runner.load_dense_checkpoint(checkpoint, {}, {"sha256": "other"}, None, "settings", "cpu")


def test_es_restores_center_when_a_candidate_fails():
    parameter = torch.nn.Parameter(torch.ones(2))
    population = Population.from_budget(4, 42, "eai")

    def interrupted(candidate):
        assert not torch.equal(parameter, torch.ones(2))
        if candidate == 1:
            raise RuntimeError("native rollout failed")

    with pytest.raises(RuntimeError, match="native rollout failed"):
        population.collect([parameter], .01, interrupted)
    assert torch.equal(parameter, torch.ones(2))


def test_source_es_uses_equal_per_reset_budget_and_fixed_executor_contract(tmp_path, monkeypatch):
    from . import source_stage2 as runner

    planner = torch.nn.Module()
    planner.lora_weight = torch.nn.Parameter(torch.zeros(1))
    planner.label_heads = torch.nn.ModuleDict({domain: torch.nn.Linear(1, 1) for domain in ("eai", "vlabench")})
    manager = BatchGradientManager(planner)
    baseline = {key: tensor.clone() for key, tensor in planner.state_dict().items()}
    active = None

    @contextmanager
    def scope(domain, *, parameter_policy):
        nonlocal active
        assert parameter_policy == "freeze_inactive"
        active = domain
        try:
            yield
        finally:
            active = None

    def eai_rollouts(_planner, _runtime, items, draws, *, greedy):
        assert active == "eai" and draws == 1 and not greedy
        assert torch.equal(planner.label_heads["vlabench"].weight, baseline["label_heads.vlabench.weight"])
        return None, [({"episode_id": key, "input_hash": key, "success": True}, {}, None) for key, _ in items]

    def predict(_planner, _runtime, rows, policy, draws, greedy, *, profile):
        assert active == "vlabench" and policy == EXECUTOR and profile == runner.SOURCE_PROFILE
        assert torch.equal(planner.label_heads["eai"].weight, baseline["label_heads.eai.weight"])
        assert draws == 1 and not greedy
        return [({"episode_id": key, "rollout_id": key, "input_hash": key}, {}, None) for key in rows]

    def score(traces, output, contract, command):
        assert contract == {"split": "training"} and command == ["native-worker"]
        assert output == tmp_path / "native"
        assert len({row["rollout_id"] for row, _, _ in traces}) == 4
        return [{**row, "success": row["es_candidate"] == 0} for row, _, _ in traces]

    monkeypatch.setattr(runner, "common_prompt", lambda _: nullcontext())
    monkeypatch.setattr(runner, "eai_rollouts", eai_rollouts)
    monkeypatch.setattr(runner, "predict", predict)
    monkeypatch.setattr(runner, "score", score)
    eai, _, vla, _, domains = runner.evolution_rollouts(
        planner, SimpleNamespace(domain_scope=scope), manager, [("eai/reset", {})], ["vla/reset"],
        tmp_path, {"split": "training"}, ["native-worker"], 1, 0,
    )
    assert len(eai) == len(vla) == runner.RECIPE["draws"]
    assert domains["eai"][2]["informative_pairs"] == 0
    assert domains["vlabench"][2]["informative_pairs"] == 1
    assert all(torch.equal(value, baseline[key]) for key, value in planner.state_dict().items())
