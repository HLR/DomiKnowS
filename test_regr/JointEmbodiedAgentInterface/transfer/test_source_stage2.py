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

    assert reward("grab", "apple_1", "putback", "fridge") == .125
    assert reward("grab", "apple_2", "putback", "fridge") == 0.
    assert reward("grab", "apple_1", "putback", "cabinet") == 0.
    assert reward("grab", "apple_1", "putback", "fridge",
                  "grab", "apple_2", "putback", "cabinet") == 1.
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

    def schedule():
        return matched_schedule(list(range(5)), ["anchor"], list(range(20)), random.Random(42),
                                generations=2, schedule_batches=batches)

    assert schedule() == schedule()
    assert [len(generation) for generation in schedule()] == [3, 3]
    assert all(len({key for key, _ in items}) == len(batch) for generation in schedule()
               for batch, _, items in generation)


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
