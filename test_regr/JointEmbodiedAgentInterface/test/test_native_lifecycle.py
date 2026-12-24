"""Check ordinary benchmark paths, including cases a replay-only adapter misses."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from domiknows.embodiedAgent import lifecycle
from domiknows.embodiedAgent.motion import SimulatorDispatch
from domiknows.embodiedAgent.planning import SafetyDFA, episode_for
from test_regr import embodied_runtime as agents
from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import bind_eai_policy
from test_regr.VLABenchAgentInterface.generation_runtime import bind_vlabench_contextual_dfa
from test_regr.VLABenchAgentInterface.constraint_compiler import bind_task_policy
from .test_joint_pipeline import joint_fixture


@pytest.mark.parametrize("joint", (False, True))
def test_native_policy_inherits_agent_and_denies_declarative_violation(joint_fixture, joint):
    examples, runtime = joint_fixture
    run = agents.application("eai", "vlabench", profile="safety-integrated")
    for domain in run.agents:
        run.agents[domain] = agents.create_agent(None, domain, profile="safety-integrated",
            predicates=["request", "allowed"], constraints=[
                dict(name="denied", formula="ifL(request('op'), allowed('op'))")])
    scene = dict(request=True, allowed=False, entities=("table", "button1"), task="select_painting")
    row = dict(request=True, allowed=False, entities=("cabinet_1",))
    with run.scope():
        world = runtime.dfa_for("vlabench", scene) if joint else bind_vlabench_contextual_dfa(
            runtime.vlabench_dfa, runtime.vlabench_vocabulary, scene)
        eai = runtime.dfa_for("eai", row) if joint else bind_eai_policy(
            runtime.eai_dfa, runtime.eai_vocabulary, row)
        vocab = runtime.vlabench_vocabulary
        labels = [vocab.label_for_token(t) for t in
                  ("skill:press", "arg:target_entity_name", "obj:1", vocab.eos_token)]
        narrowed = bind_task_policy(world, vocab, scene)
        for policy, seq in [(world, labels), (narrowed, labels),
                            (eai, examples[0]["target_action_labels"].tolist()[:2] + [runtime.eai_vocabulary.eos_label])]:
            assert isinstance(policy, SafetyDFA)
            episode = episode_for(policy)
            assert episode.agent is run.agents[episode.domain.domain]
            assert policy.base_dfa.accepts(seq)
            assert agents.reuse_bound(episode.domain.domain, policy, {}) is policy
            with pytest.raises(ValueError, match="lost"):
                agents.reuse_bound(episode.domain.domain, policy.base_dfa, {})
            assert episode.validate(seq).reason == "denied"
        assert not run.metrics["vlabench.accepted"]["positive"]
        with pytest.raises(ValueError):
            runtime.dfa_for("vlabench", {})
    assert lifecycle.current() is None


def test_native_run_checkpoint_and_model_modes(tmp_path):
    run = agents.application("eai", "vlabench", profile="safety-integrated")
    model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Dropout())
    model.train()
    model[1].eval()
    with run.scope():
        run.perform("evaluation", lambda: assert_eval(model), model=model)
        assert model.training and not model[1].training
        run.perform("reinforcement", lambda: model(torch.ones(1)), model=model)
        assert model[1].training
        path = tmp_path / "model.pt"
        lifecycle.save_checkpoint({"weights": model.state_dict()}, path)
        assert lifecycle.load_checkpoint(path)["embodied_agent"]["completed"] == run.history
    with agents.application("eai").scope(), pytest.raises(ValueError, match="weaker"):
        lifecycle.load_checkpoint(path)


def assert_eval(model):
    assert not any(module.training for module in model.modules())


@pytest.mark.parametrize("action,expected", [([0.2], True), ([2.0], False), ([np.nan], False), ([], False)])
def test_controller_cannot_dispatch_invalid_command(action, expected):
    physics = SimpleNamespace(data=SimpleNamespace(time=0.), get_state=lambda: [0.])
    calls = []

    def step(command):
        calls.append(command)
        physics.data.time += 1
        return "observed"

    env = SimpleNamespace(step=step, physics=physics, action_spec=lambda: SimpleNamespace(
        shape=(1,), minimum=-1., maximum=1.))
    dispatch = SimulatorDispatch(integrated=True)
    verdict, result = dispatch.step(env, action, 0)
    assert verdict.accepted is expected
    assert len(calls) == int(expected)
    assert result == ("observed" if expected else None)


def test_no_retry_after_stale_observation():
    calls = []
    env = SimpleNamespace(step=calls.append, physics=SimpleNamespace(data=SimpleNamespace(time=0.),
        get_state=lambda: [0.]), action_spec=SimpleNamespace(shape=(1,), minimum=-1., maximum=1.))
    dispatch = SimulatorDispatch(integrated=True)
    verdict, _ = dispatch.step(env, [0.], 0)
    assert not verdict.accepted and verdict.reason == "fresh_state"
    with pytest.raises(RuntimeError):
        dispatch.step(env, [0.], 1)
    assert len(calls) == 1


@pytest.mark.parametrize("domain", ["eai", "vlabench", "joint"])
def test_normal_entrypoint_installs_run(monkeypatch, domain):
    from test_regr.EmbodiedAgentInterface import main as eai
    from test_regr.VLABenchAgentInterface import main as vla
    from .. import main as joint
    module = {"eai": eai, "vlabench": vla, "joint": joint}[domain]

    def handler(argv):
        assert argv == ["training"]
        assert set(lifecycle.current().agents) == ({"eai", "vlabench"} if domain == "joint" else {domain})
        assert all(agents.integrated(name) for name in lifecycle.current().agents)
        return 7

    monkeypatch.setattr(module, "_main", handler)
    assert module.main(["training", "--safety-profile", "safety-integrated"]) == 7
    assert lifecycle.current() is None


def test_profile_survives_builder_scope_and_cannot_be_weakened():
    from test_regr.VLABenchAgentInterface.training import build_constraint_runtime
    with agents.application("vlabench", profile="safety-integrated").scope() as run:
        runtime = build_constraint_runtime(max_entities=2, max_operations=1, name_prefix="native_owner")
        owner = run.agents["vlabench"]
        assert owner.domain.runtime is runtime
    scene = dict(entities=("table", "button1"), task="select_painting")
    policy = runtime.dfa_for("vlabench", scene)
    assert isinstance(policy, SafetyDFA)
    assert episode_for(policy).agent is owner
    with agents.application("vlabench").scope(), pytest.raises(ValueError, match="weaker"):
        runtime.dfa_for("vlabench", scene)


def test_native_stage_settings_and_no_free_decode(tmp_path):
    (tmp_path / "vlabench.yaml").write_text(
        "extends: vlabench\nprofile: safety-integrated\nplanner: ranked\n"
        "training:\n  stages:\n    - {name: supervised, epochs: 7, lr: 0.02}\n"
        "    - {name: reinforcement, epochs: 4, lr: 0.01}\n")
    with agents.application("vlabench", directory=tmp_path).scope():
        args = SimpleNamespace(sft_epochs=3, learning_rate=.001, rl_epochs=2, rl_learning_rate=.003)
        agents.configure(args, ["--sft-epochs", "3"])
        assert (args.sft_epochs, args.learning_rate, args.rl_epochs, args.rl_learning_rate) == (3,.02,4,.01)
        args.stage2_dfa = "off"
        with pytest.raises(ValueError, match="world-aware"):
            agents.configure(args, [])


def test_native_eai_handoff_and_sampling_use_single_owner():
    from test_regr.EmbodiedAgentInterface.main import build_program
    from test_regr.EmbodiedAgentInterface.test.test_training import dummy_dataset
    rows = dummy_dataset(device="cpu", max_steps=8)
    row = rows[0]
    with agents.application("eai", profile="safety-integrated").scope() as run:
        program, bundle = build_program(
            max_steps=8, vocab=row["generation_vocab"], object_tokens=row["object_tokens"],
            action_tokens=("close",), action_sequence_tokens=row["action_tokens"],
            program_type="reinforcement", world_constraint_builders=())
        assert program.embodied_agent is run.agents["eai"]
        policy = bundle.policy_for({**row, "planning_facts": None, "observation_entity_aliases": None})
        # A missing optional observation is unknown, never an exception.
        labels = row["target_action_labels"].tolist()
        episode_for(policy).validate(labels)
        assert episode_for(policy).agent is program.embodied_agent
        assert isinstance(policy, SafetyDFA)
        with pytest.raises(ValueError, match="world-aware"):
            program._sample_trajectories("task", policy_dfa=bundle.policy_dfa)
