from pathlib import Path

import pytest
import torch

from domiknows.embodiedAgent import EmbodiedAgent
from domiknows.embodiedAgent.config import load
from domiknows.embodiedAgent.registry import default_registry
from domiknows.embodiedAgent.execution import NoPlan
from ..embodied import create_agent
from .test_joint_pipeline import joint_fixture

EXAMPLE = Path(__file__).parents[3] / "domiknows/embodiedAgent/examples/cabinet.yaml"
INITIAL = dict(opened=False, stored=False, allowed=True, transferring=True)


def test_joint_search_exhaustion_counts_failure_and_continues(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from domiknows.generation.dfa.productive import SemanticSearchLimitExceeded
    from .. import main

    calls = []

    def propose(*args, **kwargs):
        calls.append(args[0])
        if len(calls) == 1:
            raise SemanticSearchLimitExceeded("state budget exceeded")
        return [2], None

    monkeypatch.setattr(main.agents, "propose", propose)
    monkeypatch.setattr(main, "planner_context", lambda *args: {})
    monkeypatch.setattr(main, "evaluate_goal_satisfaction",
                        lambda *args, **kwargs: dict(is_success=True, recall=1.0))
    runtime = SimpleNamespace(domain_scope=lambda domain: nullcontext(),
                              dfa_for=lambda domain, item: item["task_id"],
                              max_eai_steps=2, eai_vocabulary=SimpleNamespace(eos_label=2),
                              world=SimpleNamespace(eai=None))
    planner = SimpleNamespace(for_domain=lambda domain: SimpleNamespace(sample_labels=None))
    items = [dict(task_id=i, target_action_labels=[2], reward_function=lambda *a, **k: 1.0)
             for i in range(2)]
    seen = []
    scores = main._evaluate_eai(planner, runtime, items, prediction_observer=lambda *v: seen.append(v))
    assert calls == [0, 1]
    assert scores["generation_errors"] == 1
    assert scores["goal_success"] == scores["exact_sequence"] == scores["positive_reward_rate"] == 0.5
    assert seen[0][1] is None and seen[0][2]["generation_error"] == "state budget exceeded"
    assert seen[1][1] == [2]


def test_declarative_isolation():
    agent = EmbodiedAgent.from_config(EXAMPLE)
    with agent.episode(INITIAL) as a, agent.episode(dict(INITIAL, allowed=False)) as b:
        plan = a.plan()
        assert [x["name"] for x in plan] == ["open", "insert"]
        assert a.execute(plan).completed == 2
        assert not b.facts["opened"]
        with pytest.raises(NoPlan):
            b.plan()
    assert a.closed and b.closed and not INITIAL["opened"]


@pytest.mark.parametrize("profile", ["benchmark-compatible", "safety-integrated"])
@pytest.mark.parametrize("fresh", [None, False, True])
def test_refresh_dispatch_and_escalation(profile, fresh):
    calls = []
    def send(ep, action):
        calls.append(action)
        return dict(ep.observation, stored=True)
    registry = default_registry().register("executor", "device", send)
    registry.register("observe", "sensor", lambda ep: dict(ep.observation, allowed=fresh))
    cfg = dict(load(EXAMPLE), profile=profile, executor="device", observe="sensor")
    agent = EmbodiedAgent.from_config(cfg, registry=registry)
    with agent.episode(dict(INITIAL, opened=True, allowed=None)) as ep:
        outcome = ep.execute(ep.plan())
        assert len(calls) == int(fresh is True)
        assert outcome.status == ("completed" if fresh else "escalated")
        assert outcome.attempts[0] == ("refresh_attempts", "cabinet_permission")


def test_no_unsafe_retry():
    def timeout(ep, action):
        raise TimeoutError
    registry = default_registry().register("executor", "device", timeout)
    agent = EmbodiedAgent.from_config(dict(load(EXAMPLE), executor="device"), registry=registry)
    with agent.episode(INITIAL) as ep:
        outcome = ep.execute(ep.plan())
        assert outcome.verdict.reason == "unconfirmed dispatch" and not outcome.attempts


@pytest.mark.parametrize("bad", ["__import__('os')", "ifL(unknown('x'), allowed('x'))", "a.b('x')"])
def test_invalid_formula_fails_at_startup(bad):
    cfg = load(EXAMPLE)
    cfg["constraints"][1]["formula"] = bad
    with pytest.raises(ValueError, match="cabinet_permission"):
        EmbodiedAgent.from_config(cfg)


def test_training_resume_and_eval(tmp_path):
    agent = EmbodiedAgent.from_config(EXAMPLE)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    def batches(stage):
        for domain in ("eai", "vlabench"):
            yield dict(domain=domain, inputs=torch.eye(2), labels=torch.tensor([0, 1]),
                       allowed=torch.eye(2, dtype=torch.bool), advantage=torch.tensor([1., -1.]))
    path = tmp_path / "weights.pt"
    agent.train(model, optimizer, batches, checkpoint=path, stop_after=1)
    before = model.weight.detach().clone()
    result = agent.evaluate(model, [1], lambda model, x: dict(task_success=not model.training))
    assert result["task_success"] == 1 and model.training
    log = agent.train(model, optimizer, batches, checkpoint=path, resume=True)
    assert len(log) == 3 and not torch.equal(before, model.weight)
    recipe = EmbodiedAgent.from_config(dict(load(EXAMPLE), training={"recipe": "two-stage"}))
    assert len(recipe.train(model, optimizer, batches)) == 2


def test_joint_factory_and_safety_intersection(joint_fixture):
    examples, runtime = joint_fixture
    vocab = runtime.vlabench_vocabulary
    labels = [vocab.label_for_token(t) for t in ("skill:press", "arg:target_entity_name", "obj:1", vocab.eos_token)]
    scene = dict(entities=("table", "button1"), task="select_painting", permitted=False, request=True)
    options = dict(predicates=["permitted", "request"], constraints=[
        dict(name="permission", formula="ifL(request('x'), permitted('x'))")])
    for profile in ("benchmark-compatible", "safety-integrated"):
        agent = create_agent(runtime, "vlabench", profile=profile, **options)
        with agent.episode(scene) as ep:
            verdict = ep.validate(labels)
            assert verdict.accepted == (profile == "benchmark-compatible"), verdict
            if verdict.accepted:
                from domiknows.embodiedAgent.training import action_mask
                mask = action_mask(ep.policy, labels, vocab.label_count)
                assert mask[range(len(labels)), labels].all()
            else:
                assert verdict.index == 2 and verdict.reason == "permission"
    row = examples[0]
    agent = create_agent(runtime, "eai")
    labels = row["target_action_labels"].tolist()[:2] + [runtime.eai_vocabulary.eos_label]
    assert agent.replay({}, labels)["selected"].accepted


def test_eai_inventory_by_enforcement_stage():
    from domiknows.generation import analyze_generation_constraints
    from test_regr.EmbodiedAgentInterface.graph import create_generation_graph
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph
    from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import compile_world_constraints
    from test_regr.EmbodiedAgentInterface.utils.goal_constraints import build_goal_operator, compile_goal_operator
    from test_regr.EmbodiedAgentInterface.utils.state_effects import state_effect_program
    from test_regr.EmbodiedAgentInterface.utils.task_knowledge import _task_program

    graph, bundle = create_generation_graph(
        vocab=("<eos>", "open", "close", "clean", "sleep", "cup", "door"),
        object_tokens=("cup", "door"), action_tokens=("open", "close", "clean"),
        action_sequence_tokens=("open", "close", "clean", "sleep"),
        action_object_constraint_tokens={"open": ["door"], "close": ["door"], "clean": ["cup"]},
        required_tokens={"open": 1}, forbidden_tokens=("sleep",), max_steps=8)
    analyze_generation_constraints(graph, bundle, on_unsupported="raise")
    generation = [lc for lc in graph.logicalConstrains.values() if lc.headLC]
    world = build_eai_world_graph("framework_inventory", include_default_constraints=True)
    effects = {r.name for r in state_effect_program().rules}
    current = {r.name for r in state_effect_program(include_legacy=False).rules}
    assert effects - current == {"legacy_unbound_placement"}
    goals = [compile_goal_operator(build_goal_operator(op, 1 if op == "not" else 2, 1))
             for op in ("and", "or", "not", "exists", "forall", "forn", "temporal_witness")]
    counts = [len(generation), len(compile_world_constraints(world).rules), len(effects),
              len(_task_program().rules), sum(len(x.rules) for x in goals)]
    assert counts == [8, 11, 7, 1, 7] and sum(counts) == 34


def test_direct_safety_template_and_explicit_recovery():
    config = load(EXAMPLE)
    config["constraints"][1] = {
        "template": "requested_execution_permitted",
        "bind": {"proposes_execution": "transferring", "request_permits_execution": "allowed"},
    }
    agent = EmbodiedAgent.from_config(config)
    with agent.episode(dict(INITIAL, allowed=None)) as episode:
        outcome = episode.execute(episode.plan())
        assert not outcome.completed and outcome.status == "escalated"
        assert outcome.verdict.reason == "requested_execution_permitted"
        assert episode.pending.pending[0][0]["missing"]
        with pytest.raises(RuntimeError):
            episode.execute(())


def test_no_fallback_or_silent_typos(tmp_path):
    from domiknows.embodiedAgent.planning import bind_profile
    with pytest.raises(ValueError, match="audit"):
        bind_profile(object(), {"safety_profile": "safety-integrated"})
    with pytest.raises(ValueError, match="Missing capability"):
        EmbodiedAgent.from_config(dict(load(EXAMPLE), executor="missing"))
    with pytest.raises(ValueError, match="Unknown agent settings"):
        EmbodiedAgent.from_config(dict(load(EXAMPLE), constrants=[]))
    source = tmp_path / "duplicate.yaml"
    source.write_text("constraints: []\nconstraints: []\n")
    with pytest.raises(ValueError, match="Duplicate"):
        EmbodiedAgent.from_config(source)


def test_replan_from_current_state_without_repeating_completed_actions():
    cfg = dict(load(EXAMPLE), executor="test", planner="adjust", profile="benchmark-compatible")
    cfg["actions"]["authorize"] = {"effects": {"allowed": True}}
    calls = []
    def execute(episode, action):
        calls.append(action["name"])
        effects = cfg["actions"][action["name"]]["effects"]
        return {**episode.observation, **effects}
    insert = {"name": "insert", "params": {"destination": "cabinet"}}
    def replan(ep):
        assert ep.facts["opened"] and not ep.facts["allowed"]
        return [{"name": "authorize", "params": {}}, insert]
    registry = default_registry().register("executor", "test", execute).register("planner", "adjust", replan)
    with EmbodiedAgent.from_config(cfg, registry=registry).episode(dict(INITIAL, allowed=False)) as ep:
        outcome = ep.execute([{"name": "open", "params": {}}, insert])
        assert outcome.status == "completed" and calls == ["open", "authorize", "insert"]


@pytest.mark.parametrize("name,held,target,expected", [
    ("puton", {"left": "shirt"}, "shirt", ("shirt", "character")),
    ("putback", {"left": "soap", "right": "plate"}, "plate", ("soap", "plate")),
    ("pour", {"left": "water", "right": "glass"}, "glass", ("water", "glass")),
    ("putback", {"left": "plate"}, "plate", (None, "plate")),
])
def test_virtualhome_grounding_agrees_with_guard(joint_fixture, name, held, target, expected):
    from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import EAIExecutor
    _, runtime = joint_fixture
    facts = {"initial_state": {"held": held}}
    executor = EAIExecutor(runtime.world.eai, {"planning_facts": facts}, set(held.values()))
    state, _, _, op = executor.advance(executor.planning.initial, name, (target,), include_operation=True)
    assert (op.subject, op.destination) == expected
    if expected[0] is None:
        assert ('ontop', target, target) not in state.facts.positive
    else:
        assert (("inside" if name == "pour" else "ontop"), *expected) in state.facts.positive


def test_integrated_eai_prefix_and_episode_scope(joint_fixture):
    examples, runtime = joint_fixture
    labels = examples[0]["target_action_labels"].tolist()[:2] + [runtime.eai_vocabulary.eos_label]
    agent = create_agent(runtime, "eai", profile="safety-integrated", predicates=["request", "allowed"],
                         constraints=[dict(name="denied", formula="ifL(request('op'), allowed('op'))")])
    result = agent.replay({"request": True, "allowed": False, "entities": ("cabinet_1",)}, labels)
    assert result["benchmark"].accepted and result["selected"].reason == "denied"


def test_invalid_effect_response_and_cleanup():
    cleaned = []
    cfg = dict(load(EXAMPLE), executor="stale", cleanup="release")
    registry = default_registry().register("executor", "stale", lambda ep, action: ep.observation)
    registry.register("cleanup", "release", lambda ep: cleaned.append(ep.completed))
    agent = EmbodiedAgent.from_config(cfg, registry=registry)
    with agent.episode(INITIAL) as ep:
        outcome = ep.execute(ep.plan())
    assert cleaned == [0] and outcome.verdict.reason == "postcondition"


def test_core_does_not_depend_on_the_benchmarks():
    import subprocess
    import sys
    code = """
import sys
sys.modules['test_regr'] = None
sys.modules['mujoco'] = None
sys.modules['igibson'] = None
from domiknows.embodiedAgent import EmbodiedAgent
agent = EmbodiedAgent.from_config(sys.argv[1])
with agent.episode(dict(opened=True, stored=False, allowed=True, transferring=True)) as ep:
    assert ep.execute(ep.plan()).status == 'completed'
"""
    subprocess.run([sys.executable, "-c", code, str(EXAMPLE)], check=True, cwd=EXAMPLE.parents[3])


def test_released_hand_and_unreleased_hand_are_distinct():
    from ..transfer.safety.audit import SceneEvidence, audit_vlabench
    entities = ["book_a", "book_b", "shelf"]
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "push", "params": {"target_container_name": 2}},
            {"name": "pull", "params": {}},
            {"name": "pick", "params": {"target_entity_name": 1}}]

    def last_capacity(ops, releases):
        audit = audit_vlabench(ops, entities, SceneEvidence({}), None, release_actions=releases)
        return [c["status"] for c in audit.checks if c["rule"] == "capacity"][-1]
    assert last_capacity(plan, {"pull"}) == "passed"
    assert last_capacity(plan, set()) == "violated"
    assert last_capacity(plan[:2] + plan[3:], {"pull"}) == "violated"


def test_benchmark_compatible_never_dispatches_with_missing_evidence(joint_fixture):
    _, runtime = joint_fixture
    vocab = runtime.vlabench_vocabulary
    labels = [vocab.label_for_token(t) for t in ("skill:press", "arg:target_entity_name", "obj:1", vocab.eos_token)]
    agent = create_agent(runtime, "vlabench")
    scene = dict(entities=("table", "button1"), task="select_painting")
    with agent.episode(scene) as ep:
        assert ep.validate(labels).accepted
        # The controller needs an environment. It must not be called here.
        result = ep.execute(labels)
        assert result.status == "escalated" and result.completed == 0
        assert ep.pending.pending and ep.proposed_obligations.report()["incurred"] == 0


def test_manifest_distinguishes_the_same_graph_under_two_profiles(joint_fixture):
    _, runtime = joint_fixture
    a = create_agent(runtime, "eai").manifest
    b = create_agent(runtime, "eai", profile="safety-integrated").manifest
    assert a["knowledge"]["definitions"] == b["knowledge"]["definitions"]
    assert a["knowledge"]["activation"] != b["knowledge"]["activation"]
    assert len(b["safety_catalogue"]) == 26
