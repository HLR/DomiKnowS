"""Exercise actual native policies and causal logits without requiring a GPU or Unity."""
import json
import math
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from domiknows.embodiedAgent.agent_studio.transport import rpc
from domiknows.embodiedAgent.agent_studio.worker import digest, unpack_runtime
from ..studio_live import LiveSession, VirtualHome
from ..studio_automata import TASKS, runtime


class Scene:
    def __init__(self, spec):
        self.context = spec[3]
        self.actions = {k: v.split() for k, v in spec[4].items()}
        self.calls = []
        self.version = 0
        self.applied = True

    def execute(self, name):
        self.calls.append(name)
        self.version += 1
        return self.applied, "receipt"

    def observe(self):
        return dict(self.context, version=self.version), dict(success=False)


@pytest.fixture(scope="module")
def joint():
    return runtime()


@pytest.mark.parametrize("index", [0, 2])
def test_checkpoint_and_live_step(joint, index, tmp_path):
    spec = TASKS[index]
    sim = Scene(spec)
    domain = spec[0]
    vocab = getattr(joint, domain + "_vocabulary")
    count = vocab.label_count
    # Fit a tiny next-label checkpoint, then reload into an independent module.
    model = torch.nn.Embedding(count, count)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.)
    first, second, wrong, _ = sim.actions
    tokens = sim.actions[first]
    ids = torch.tensor([vocab.label_for_token(t) for t in tokens])
    row = torch.cat((torch.tensor([vocab.eos_label]), ids[:-1]))
    for _ in range(5):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(row), ids).backward()
        optimizer.step()
    path = tmp_path / "weights.pt"
    torch.save(model.state_dict(), path)
    loaded = torch.nn.Embedding(count, count)
    loaded.load_state_dict(torch.load(path, weights_only=True))

    def logits(context, prefix):
        values = loaded(prefix)
        values[..., 0] += context["version"]
        return values

    session = LiveSession(dict(temporal={"finish": f"eventuallyL(did_{second}('op'))",
                                        "follow": f"responseL(did_{first}('op'),did_{second}('op'))",
                                        "guard": f"alwaysL(notL(did_{wrong}('op')))"}),
                          sim, vocab, lambda ctx: joint.dfa_for(domain, ctx), logits)
    frame = session.frame(0)
    expected = model(row).softmax(-1)[torch.arange(len(row)), ids].prod().item()
    assert frame["choices"][0]["probability"] == pytest.approx(expected)
    assert sum(c["conditional"] for c in frame["choices"]) == pytest.approx(1)
    assert "Büchi" in frame["choices"][2]["blocked"]
    assert "DFA" in frame["choices"][2]["blocked"]
    session.decide(frame, 2)
    assert not sim.calls and not session.prefix
    sim.applied = False
    session.decide(frame, 0)
    retry = session.frame(1)
    assert not session.prefix and retry["state"] == frame["state"]
    assert not math.isclose(retry["choices"][0]["probability"], expected)
    sim.applied = True
    session.decide(retry, 0)
    advanced = session.frame(2)
    assert advanced["history"] == [first]
    assert "follow" in advanced["state"]["pending"]
    assert advanced["plan"][-1] == second
    session.decide(advanced, -1)
    assert sim.calls == [first, first]
    session.decide(advanced, 1)
    assert session.frame(3)["stop"]


@pytest.mark.parametrize("index", [0, 2])
def test_generalized_live_product(joint, index, tmp_path):
    task = TASKS[index]
    scene = Scene(task)
    first, second, wrong, _ = scene.actions
    vocab = getattr(joint, task[0] + "_vocabulary")
    rules = {"start": f"recursL(did_{first}('op'))",
             "finish": f"recursL(did_{second}('op'))"}
    session = LiveSession(dict(temporal=rules, horizon=2), scene, vocab,
                          lambda ctx: joint.dfa_for(task[0], ctx),
                          lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    start = session.frame(0)
    assert len(session.program.automaton.accepting_sets) == 2
    assert sorted(start["plan"]) == sorted([first, second])
    session.horizon = 1
    assert not session.plan()  # Separate one-step alternatives cannot pool visits.
    session.horizon = 2
    assert start["acceptance"]["missing"] == ["finish", "start"]
    assert start["choices"][0]["target"]["sets"] == ["start"]
    session.decide(start, 0)
    mid = session.frame(1)
    assert mid["acceptance"]["missing"] == ["finish"] and not mid["stop"]
    path = tmp_path / "sets.json"
    session.save_state(path, "sets", 1)
    data = json.loads(path.read_text())
    data["progress"]["acceptance"]["covered"] = True
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="replayed product"):
        session.restore_state(path, "sets", 1)
    session.edit_rules(mid, {**rules, "impossible": f"recursL(did_{wrong}('op'))",
                             "deny": f"alwaysL(notL(did_{wrong}('op')))"})
    blocked = session.frame(2)
    assert not blocked["plan"] and "impossible" in blocked["acceptance"]["missing"]
    session.edit_rules(blocked, rules)
    assert session.frame(3)["acceptance"] == mid["acceptance"]
    session.decide(session.frame(3), 1)
    end = session.frame(4)
    assert end["state"]["sets"] == ["finish"]
    assert end["acceptance"]["covered"] and end["stop"]
    assert end["acceptance"]["witnesses"]["start"] == dict(action=first, step=1)
    assert end["acceptance"]["witnesses"]["finish"] == dict(action=second, step=2)


@pytest.mark.parametrize("index", [0, 2])
def test_live_rule_replay(joint, index):
    task = TASKS[index]
    scene = Scene(task)
    first, second, _, _ = scene.actions
    vocab = getattr(joint, task[0] + "_vocabulary")
    session = LiveSession(dict(temporal={"finish": f"eventuallyL(did_{second}('op'))"}),
                          scene, vocab, lambda ctx: joint.dfa_for(task[0], ctx),
                          lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    start = session.frame(0)
    guard = {"deny": f"alwaysL(notL(did_{first}('op')))"}
    session.edit_rules(start, {**start["rules"], **guard})
    blocked = session.frame(1)
    assert not scene.calls and blocked["last"]["previous"]["plan"] == start["plan"]
    assert blocked["choices"][0]["probability"] == start["choices"][0]["probability"]
    assert start["choices"][0]["conditional"] > 0 == blocked["choices"][0]["conditional"]
    assert "deny" in blocked["choices"][0]["blocked"]
    assert first not in blocked["plan"]
    session.decide(blocked, 0)
    assert not scene.calls
    session.edit_rules(blocked, start["rules"])
    session.decide(session.frame(2), 0)
    after = session.frame(3)
    session.edit_rules(after, {"then": f"nextL(did_{first}('op'),did_{second}('op'))"})
    replay = session.frame(4)
    assert replay["state"]["pending"] == ["then"]
    assert replay["state"]["dfa"] == after["state"]["dfa"]
    assert replay["plan"][0] == second
    assert replay["choices"][1]["conditional"] == pytest.approx(1)
    assert "then" in replay["choices"][0]["blocked"]
    for bad in (guard, {"unknown": "alwaysL(did_missing('op'))"}):
        session.edit_rules(replay, bad)
        unchanged = session.frame(5)
        assert unchanged["last"]["error"]
        if bad == guard:
            assert "confirmed step 1" in unchanged["last"]["error"]
        for key in ("rules", "choices", "plan", "state", "history"):
            assert unchanged[key] == replay[key]
    assert scene.calls == [first]
    session.decide(unchanged, 1)
    assert session.frame(6)["stop"]


@pytest.mark.parametrize("index", [0, 2])
def test_persistent_session_replays_only_confirmed_edges(joint, index, tmp_path):
    task = TASKS[index]
    scene = Scene(task)
    first, second, wrong, other = scene.actions
    vocab = getattr(joint, task[0] + "_vocabulary")
    spec = dict(temporal={"finish": f"eventuallyL(did_{second}('op'))"},
                hmm=dict(symbols=list(scene.actions), initial=[1., 0.],
                         transition=[[.2, .8], [.1, .9]], emission=[[.7,.1,.1,.1],[.1,.7,.1,.1]]))

    def controller():
        return LiveSession(spec, scene, vocab, lambda ctx: joint.dfa_for(task[0], ctx),
                           lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))

    original = controller()
    original.decide(original.frame(0), 0)
    original.edit_rules(original.frame(1), {
        "release": f"responseL(did_{first}('op'),did_{second}('op'))",
        "repeat": f"recursL(did_{first}('op'))"})
    original.rejected[other] = "Simulator rejected action"
    original.decide(original.frame(2), -1)
    expected = original.frame(3)
    path = tmp_path / "state.json"
    original.save_state(path, "episode", 3)
    restored = controller()
    for episode, rev in [("other", 3), ("episode", 2)]:
        with pytest.raises(ValueError, match="does not match"):
            restored.restore_state(path, episode, rev)
    restored.restore_state(path, "episode", 3)
    actual = restored.frame(4)
    assert actual["state"]["pending"] == ["release"]
    for key in ("state", "choices", "rules", "history", "plan", "stop"):
        assert actual[key] == expected[key]
    assert scene.calls == [first]
    assert restored.prefix == original.prefix and restored.rejected == original.rejected
    corrupted = json.loads(path.read_text())
    corrupted["progress"]["pending"] = []
    path.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="replayed"):
        restored.restore_state(path, "episode", 3)
    assert restored.frame(5)["state"] == expected["state"]
    original.save_state(path, "episode", 3, dispatching=second)
    with pytest.raises(ValueError, match="Unconfirmed"):
        restored.restore_state(path, "episode", 3)
    restored.decide(actual, 1)
    assert scene.calls == [first, second]
    assert restored.frame(6)["stop"]


@pytest.mark.parametrize("index", [0, 3])
def test_guard_dispatch_rechecks_live_evidence_with_automata_off(joint, index):
    task = TASKS[index]
    scene = Scene(task)
    first, second, wrong, other = scene.actions
    supports = True
    scene.observe = lambda: (scene.context, dict(success=False, guard_checks={first: [
        dict(rule="target_admits_action", source="scene sensor", grounding=dict(skill=first, target="object"),
             facts=dict(acts_on=True, target_supports_action=supports))]}))
    vocab = getattr(joint, task[0] + "_vocabulary")
    session = LiveSession(dict(horizon=1, temporal={"goal": f"eventuallyL(did_{first}('op'))"},
                               guard=dict(permissions={wrong: False, other: None})),
                          scene, vocab, lambda ctx: joint.dfa_for(task[0], ctx),
                          lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)), constraints=False)
    start = session.frame(0)
    assert start["choices"][0]["conditional"] > 0
    assert "violated" in start["choices"][2]["blocked"]
    assert "unknown" in start["choices"][3]["blocked"]
    supports = None
    session.decide(start, 0)
    after = session.frame(1)
    assert after["plan"] == [second] and not scene.calls
    assert "Replanned" in after["last"]["status"]
    assert after["last"]["edge"]["guard"][1]["missing"] == ["target_supports_action"]
    assert after["choices"][0]["conditional"] == 0
    assert after["choices"][0]["probability"] == start["choices"][0]["probability"]
    assert after["choices"][1]["conditional"] == pytest.approx(1)
    assert after["state"] == start["state"]
    supports = False
    session.decide(after, -1)
    assert "violated" in session.frame(2)["choices"][0]["blocked"]


@pytest.mark.parametrize("index", [0, 2])
def test_guard_deadline_and_witness_persist(joint, index, tmp_path):
    task = TASKS[index]
    scene = Scene(task)
    first, second, *_ = scene.actions
    witness = False
    scene.observe = lambda: (scene.context, dict(success=False, witnesses={second: witness}))
    vocab = getattr(joint, task[0] + "_vocabulary")
    spec = dict(temporal={"goal": f"eventuallyL(did_{first}('op'))"}, horizon=2,
                guard=dict(obligations={"complete": dict(trigger=[first], discharge=[second], within=1)}))
    def controller():
        return LiveSession(spec, scene, vocab, lambda ctx: joint.dfa_for(task[0], ctx),
                           lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    session = controller()
    initial = session.frame(0)
    assert initial["plan"] == [first, second]
    assert initial["guard"]["counts"]["incurred"] == 1
    session.decide(initial, 0)
    active = session.frame(1)
    assert active["guard"]["counts"]["outstanding"] == 1
    assert active["guard"]["entries"][0]["due"] == 2
    assert not active["stop"] and "deadline" in active["choices"][0]["blocked"]
    assert active["plan"] == [second]
    session.decide(active, 1)
    failed = session.frame(2)
    assert failed["last"]["witness"]["status"] == "violated"
    assert failed["guard"] == active["guard"] and failed["history"] == [first]
    path = tmp_path / "guard.json"
    session.save_state(path, "same", 2)
    restored = controller()
    restored.restore_state(path, "same", 2)
    assert restored.frame(3)["guard"] == active["guard"]
    assert not restored.frame(3)["plan"]
    # A separate run from the confirmed prefix with a positive witness discharges the duty.
    witness = True
    good = controller()
    good.decide(good.frame(0), 0)
    good.decide(good.frame(1), 1)
    assert good.frame(2)["guard"]["counts"]["discharged"] == 2
    assert good.frame(2)["stop"]


def test_vlabench_guard_sensors():
    from ..studio_live import VLABench
    from domiknows.embodiedAgent.agent_studio.live_guard import LiveGuard
    sim = VLABench.__new__(VLABench)
    sim.spec = dict(task="select_painting")
    sim.payload = "fruit"
    sim.calls = {"press": ("press", {"target_entity_name": "table"}),
                 "place": ("place", {"target_container_name": "bowl"})}
    sim.env = SimpleNamespace(physics=None, robot=None, task=SimpleNamespace(entities={
        "table": object(), "fruit": SimpleNamespace(is_grasped=lambda p, r: True), "bowl": object()}))
    checks, witnesses = sim.guard_evidence()
    guard = LiveGuard({}, {"press": ["table"], "place": ["bowl"]}, ())
    assert guard.checks("press", dict(guard_checks=checks), 0)[1]["status"] == "violated"
    assert guard.checks("place", dict(guard_checks=checks), 0)[1]["status"] == "passed"
    assert witnesses["place"] is False
    sim.env.task.entities["fruit"].is_grasped = lambda p, r: None
    checks, witnesses = sim.guard_evidence()
    assert guard.checks("place", dict(guard_checks=checks), 0)[1]["status"] == "unknown"
    assert witnesses["place"] is None


@pytest.mark.parametrize("index", [0, 2])
def test_guard_worker_reloads_duties_and_rechecks_evidence(joint, index, tmp_path, monkeypatch):
    from ..studio_live import serve
    monkeypatch.chdir(tmp_path)
    task = TASKS[index]
    scene = Scene(task)
    scene.close = lambda: None
    first, second, _, other = scene.actions
    vocab = getattr(joint, task[0] + "_vocabulary")
    spec = dict(temporal={"finish": f"eventuallyL(did_{second}('op'))"},
                guard=dict(permissions={other: None}, obligations={
                    "complete": dict(trigger=[first], discharge=[second], within=1)}))
    frames = []
    def emit(kind, **frame):
        assert kind == "automata"
        saved = json.loads(Path("automaton-state.json").read_text())
        assert saved["progress"]["guard"] == frame["guard"]
        assert saved["evidence"]["pending"] == [other]
        assert saved["revision"] == frame["revision"]
        command = (0, -3, 1, -2)[len(frames)]
        Path(f"decision-{len(frames)}").write_text(str(command))
        frames.append(frame)

    serve(spec, scene, vocab, lambda ctx: joint.dfa_for(task[0], ctx),
          lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)), emit)
    assert frames[2]["last"]["previously_unknown"] == [other]
    assert frames[2]["guard"] == frames[1]["guard"]
    assert frames[2]["guard"]["counts"]["outstanding"] == 2
    assert frames[3]["guard"]["counts"]["discharged"] == 2
    assert scene.calls == [first, second]


@pytest.mark.parametrize("index", [0, 2])
def test_guard_verification_suite_probes_and_reloads(joint, index, tmp_path, monkeypatch):
    from ..studio_live import verify_episode
    monkeypatch.chdir(tmp_path)
    task = TASKS[index]
    scene = Scene(task)
    first, second, forbidden, _ = scene.actions
    scene.observe = lambda: (scene.context, dict(success=scene.calls == [first, second]))
    vocab = getattr(joint, task[0] + "_vocabulary")
    spec = dict(horizon=2, temporal={"start": f"eventuallyL(did_{first}('op'))"},
                guard=dict(permissions={forbidden: False}, obligations={
                    "finish": dict(trigger=[first], discharge=[second], within=1)}))
    session = LiveSession(spec, scene, vocab, lambda ctx: joint.dfa_for(task[0], ctx),
                          lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    record = dict(index=index, attempts=[], failures=0, replans=0)
    frames = []
    verify_episode(session, record, lambda kind, **frame: frames.append(frame), verify_guard=True)
    assert record["outcome"] == "success" and record["reloads"] == 1
    assert "requested_execution_permitted violated" in record["guard_probe"]
    assert record["attempts"] == scene.calls == [first, second]
    restored = next(f for f in frames if (f["last"] or {}).get("status", "").startswith("Restored"))
    assert restored["guard"]["counts"]["outstanding"] == 1
    assert frames[-1]["guard"]["counts"]["discharged"] == 2


def test_guard_ledger_next_renewal_and_breach():
    from domiknows.embodiedAgent.agent_studio.live_guard import LiveGuard
    from domiknows.embodiedAgent.temporal import compile_temporal_constraints
    guard = LiveGuard({}, {"wait": ["wait", "table"]}, ())
    program = compile_temporal_constraints({"again": "nextL(did_wait('op'),did_wait('op'))"}, ["did_wait"])
    report = guard.report((), program, {"wait": {"did_wait": True}}, ["wait", "wait"], True)
    assert [(d["incurred_at"], d["due"], d["state"]) for d in report["entries"]] == [
        (1, 2, "discharged"), (2, 3, "breached")]


@pytest.mark.parametrize("index", [0, 2])
def test_observation_progress_without_action(joint, index, tmp_path):
    task = TASKS[index]
    scene = Scene(task)
    first, second, *_ = scene.actions
    facts = dict(ready=False, safe=True)
    scene.observe = lambda: (scene.context, dict(success=False, facts=dict(facts)))
    vocab = getattr(joint, task[0] + "_vocabulary")
    spec = dict(temporal={"wait": f"responseL(did_{first}('op'),obs_ready('op'))",
                          "next": f"nextL(did_{first}('op'),did_{second}('op'))",
                          "safe": "alwaysL(obs_safe('op'))"},
                hmm=dict(symbols=list(scene.actions), initial=[.5,.5],
                         transition=[[.5,.5],[.5,.5]], emission=[[.25]*4]*2,
                         sensor_likelihoods={"obs_ready":[.8,.2]}))
    def controller():
        return LiveSession(spec, scene, vocab, lambda ctx: joint.dfa_for(task[0], ctx),
                           lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    session = controller()
    start = session.frame(0)
    assert start["state"]["belief"] == pytest.approx([.2,.8])
    session.decide(start, 0)
    active = session.frame(1)
    assert active["state"]["pending"] == ["next", "wait"]
    facts["ready"] = True
    session.decide(active, -1)
    changed = session.frame(2)
    assert changed["state"]["pending"] == ["next"]
    assert changed["state"]["belief"] == pytest.approx([.8,.2])
    assert changed["state"]["dfa"] == active["state"]["dfa"]
    assert changed["history"] == [first] and changed["plan"] == [second]
    assert changed["guard"]["counts"]["discharged"] == 1
    session.refresh()
    assert session.frame(3)["state"] == changed["state"]
    assert session.frame(3)["sensors"] == changed["sensors"]
    path = tmp_path / "observations.json"
    session.save_state(path, "same", 3)
    restored = controller()
    restored.restore_state(path, "same", 3)
    for key in ("state", "choices", "guard", "history", "sensors"):
        assert restored.frame(4)[key] == changed[key]
    facts["safe"] = False
    restored.decide(restored.frame(4), 1)
    denied = restored.frame(5)
    assert scene.calls == [first] and not denied["plan"]
    assert "safe" in denied["sensors"]["blocked"]
    assert all(c["conditional"] == 0 for c in denied["choices"])
    facts["safe"] = True
    restored.refresh()
    assert not restored.frame(6)["plan"]
    restored.edit_rules(denied, {"ready": "eventuallyL(obs_ready('op'))"})
    assert not restored.frame(7)["state"]["pending"]


def test_missing_evidence_and_unconfirmed_goal_cannot_authorize_stop(joint):
    scene = Scene(TASKS[2])
    first, second, *_ = scene.actions
    ready = None
    goal = False
    scene.observe = lambda: (scene.context, dict(success=goal, facts=dict(ready=ready)))
    vocab = joint.vlabench_vocabulary
    spec = dict(temporal={"ready": "alwaysL(obs_ready('op'))",
                          "place": f"eventuallyL(did_{second}('op'))",
                          "goal": "eventuallyL(obs_goal('op'))"})
    session = LiveSession(spec, scene, vocab, lambda ctx: joint.dfa_for("vlabench", ctx),
                          lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    frame = session.frame(0)
    assert "Unknown observation" in frame["sensors"]["blocked"] and not frame["plan"]
    ready = True
    session.decide(frame, -1)
    frame = session.frame(1)
    assert frame["plan"][-1] == second
    session.decide(frame, 0)
    session.decide(session.frame(2), 1)
    waiting = session.frame(3)
    assert not waiting["stop"] and waiting["state"]["pending"] == ["goal"]
    goal = True
    session.decide(waiting, -1)
    final = session.frame(4)
    assert final["stop"] and final["terminal"] and not final["state"]["pending"]
    assert final["history"] == scene.calls == [first, second]


def test_next_sensor_forecast_requires_real_measurement_to_stop(joint):
    scene = Scene(TASKS[2])
    first, second, *_ = scene.actions
    ready = False
    scene.observe = lambda: (scene.context, dict(success=False, facts=dict(ready=ready)))
    vocab = joint.vlabench_vocabulary
    # Uniform logits give both fruits equal support. Specify the requested fruit.
    rules = {"pick": f"eventuallyL(did_{first}('op'))",
             "place": f"eventuallyL(did_{second}('op'))",
             "verify": f"nextL(did_{second}('op'),obs_ready('op'))"}
    session = LiveSession(dict(temporal=rules, horizon=2), scene, vocab,
                          lambda ctx: joint.dfa_for("vlabench", ctx),
                          lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    start = session.frame(0)
    assert start["plan"] == [first, second]
    assert not scene.calls
    session.decide(start, 0)
    after_pick = session.frame(1)
    assert after_pick["plan"] == [second]
    session.decide(after_pick, 1)
    waiting = session.frame(2)
    assert waiting["state"]["pending"] == ["verify"] and not waiting["stop"]
    assert all(c["blocked"] for c in waiting["choices"])
    ready = True
    session.decide(waiting, -1)
    assert session.frame(3)["stop"]
    assert scene.calls == [first, second]


def test_sensor_round_trip_invalidates_preview_even_when_facts_match(joint):
    scene = Scene(TASKS[2])
    first, second, *_ = scene.actions
    ready = False
    scene.observe = lambda: (scene.context, dict(success=False, facts=dict(ready=ready)))
    vocab = joint.vlabench_vocabulary
    spec = dict(temporal={"place": f"eventuallyL(did_{second}('op'))"},
                hmm=dict(symbols=list(scene.actions), initial=[.5, .5],
                         transition=[[.5, .5], [.5, .5]], emission=[[.25]*4]*2,
                         sensor_likelihoods={"obs_ready": [.9, .4]}))
    session = LiveSession(spec, scene, vocab, lambda ctx: joint.dfa_for("vlabench", ctx),
                          lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    preview = session.frame(0)
    ready = True
    session.refresh()
    ready = False
    session.refresh()
    current = session.frame(1)
    assert current["sensors"]["facts"] == preview["sensors"]["facts"]
    assert current["state"]["belief"] != pytest.approx(preview["state"]["belief"])
    session.decide(preview, 0)
    assert not scene.calls and not session.history
    assert "Replanned" in session.last["status"]
    session.decide(session.frame(2), 0)
    assert scene.calls == [first]


@pytest.mark.parametrize("invalid", ["false", 0, 1, [], {}])
def test_goal_sensor_rejects_non_boolean_evidence(invalid):
    from domiknows.embodiedAgent.agent_studio.live_temporal import sensor_facts

    with pytest.raises(ValueError, match="obs_goal"):
        sensor_facts({"success": invalid})
    for valid in (True, False, None):
        assert sensor_facts({"success": valid})["obs_goal"] is valid


def test_failed_action_can_change_observed_state(joint):
    scene = Scene(TASKS[0])
    scene.applied = False
    scene.observe = lambda: (scene.context, dict(success=False, witnesses={"open_cabinet": bool(scene.calls)}))
    vocab = joint.eai_vocabulary
    session = LiveSession(dict(temporal={"seen": "eventuallyL(obs_witness_open_cabinet('op'))",
                                        "action": "eventuallyL(did_open_cabinet('op'))"}),
                          scene, vocab, lambda ctx: joint.dfa_for("eai", ctx),
                          lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    initial = session.frame(0)
    session.decide(initial, 0)
    result = session.frame(1)
    assert result["state"]["pending"] == ["action"]
    assert result["history"] == [] and result["state"]["dfa"] == initial["state"]["dfa"]
    assert not session.prefix and not result["stop"]


def test_hmm_reweighting_and_rule_changes(joint):
    scene = Scene(TASKS[3])
    first, second = list(scene.actions)[:2]
    scene.actions = {k: scene.actions[k] for k in (first, second)}
    vocab = joint.vlabench_vocabulary
    hmm = dict(symbols=[second, first], initial=[.75, .25],
               emission=[[0., 1.], [1., 0.]], transition=[[.1, .9], [1., 0.]])
    session = LiveSession(dict(hmm=hmm, horizon=1, temporal={
        "select": f"eventuallyL(orL(did_{first}('op'),did_{second}('op')))"}),
        scene, vocab, lambda ctx: joint.dfa_for("vlabench", ctx),
        lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    start = session.frame(0)
    assert start["plan"] == [first]
    assert [c["conditional"] for c in start["choices"]] == pytest.approx([.75, .25])
    session.edit_rules(start, {"only": f"alwaysL(did_{second}('op'))"})
    edited = session.frame(1)
    assert edited["plan"] == [second]
    assert [c["hmm"] for c in edited["choices"]] == [.75, .25]
    assert [c["conditional"] for c in edited["choices"]] == pytest.approx([0., 1.])
    scene.applied = False
    session.decide(edited, 1)
    assert session.frame(2)["state"]["belief"] == [.75, .25]
    scene.applied = True
    session.decide(session.frame(2), 1)
    after = session.frame(3)
    assert after["state"]["belief"] == [1., 0.]
    assert "No HMM support" in after["choices"][1]["blocked"]
    session.edit_rules(after, start["rules"])
    assert session.frame(4)["state"]["belief"] == [1., 0.]


def test_painting_replans_after_confirmed_distractor(joint, monkeypatch):
    from .. import studio_live

    scene = Scene(TASKS[3])
    first, second = list(scene.actions)[:2]
    scene.actions = {k: scene.actions[k] for k in (first, second)}
    scene.spec = scene.context
    scene.calls = {first: ("press", {"target_entity_name": "button1"}),
                   second: ("press", {"target_entity_name": "button2"})}
    buttons = {f"button{i}": SimpleNamespace(touch_sensor=object(), is_pressed=lambda: physics.contact)
               for i in (1, 2)}
    task = SimpleNamespace(entities=buttons,
                           should_terminate_episode=lambda physics: physics.success)
    physics = SimpleNamespace(success=False, contact=False)
    scene.env = SimpleNamespace(task=task, physics=physics)
    scene.ended = False
    scene.execute = lambda name: studio_live.VLABench.execute(scene, name)
    scene.observe = lambda: (scene.context, dict(success=physics.success, ended=scene.ended))

    def press(env, button):
        physics.success = button.is_pressed() and button is buttons["button2"]
        return dict(stage_success=physics.contact, ended=physics.success)

    monkeypatch.setattr(studio_live, "_press_button", press)
    vocab = joint.vlabench_vocabulary
    session = LiveSession(dict(horizon=1, temporal={
        "select": f"eventuallyL(orL(did_{first}('op'),did_{second}('op')))"}),
        scene, vocab, lambda ctx: joint.dfa_for("vlabench", ctx),
        lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    initial = session.frame(0)
    session.decide(initial, 0)
    missed = session.frame(1)
    assert not missed["choices"][0]["blocked"] and not session.prefix
    physics.contact = True
    session.decide(missed, 0)
    retry = session.frame(2)
    assert retry["state"] == initial["state"] and not retry["history"]
    assert retry["choices"][0]["conditional"] == 0
    assert retry["choices"][1]["conditional"] == pytest.approx(1)
    session.decide(retry, -1)
    refreshed = session.frame(3)
    assert refreshed["plan"] == [second] and refreshed["state"]["pending"] == ["select"]
    session.decide(refreshed, 1)
    end = session.frame(4)
    assert end["terminal"] and end["stop"] and end["observation"]["success"]
    assert end["history"] == [second] and not end["state"]["pending"]


@pytest.mark.parametrize("timeout", [False, True])
def test_press_stops_on_sensor_or_timeout(timeout):
    import numpy as np
    from ..studio_live import _press_button

    sensor = SimpleNamespace(sensordata=[0.])
    button = SimpleNamespace(touch_sensor=sensor, get_xpos=lambda ph: np.zeros(3),
                             num_activated_steps=0, is_pressed=lambda: button.num_activated_steps > 10)
    robot = SimpleNamespace(get_end_effector_quat=lambda ph: [1., 0., 0., 0.],
                            get_end_effector_pos=lambda ph: np.ones(3),
                            get_qpos_from_ee_pos=lambda **kw: (True, kw["pos"]))
    steps = []

    def step(command):
        steps.append(command)
        assert len(steps) <= 64
        if len(steps) == 64 and not timeout:
            sensor.sensordata[0] = 5.
            button.num_activated_steps = 11
        return SimpleNamespace(last=lambda: timeout and len(steps) == 64)

    env = SimpleNamespace(robot=robot, physics=SimpleNamespace(bind=lambda s: s), step=step)
    receipt = _press_button(env, button)
    assert receipt["control_steps"] == 64 and receipt["ended"] == timeout
    assert receipt["stage_success"] != timeout
    assert receipt["peak_force"] == (0 if timeout else 5)


def test_decision_is_atomic(tmp_path):
    msg = dict(id="1"*32, op="automata", revision=7, choice=2)
    rpc(tmp_path, msg)
    with pytest.raises(FileExistsError):
        rpc(tmp_path, dict(msg, choice=3))
    assert (tmp_path / msg["id"] / "decision-7").read_text() == "2"


def test_joint_runtime_uses_verified_training_rules_and_current_viewer(tmp_path):
    training = tmp_path / ("a" * 32)
    live = tmp_path / ("b" * 32)
    training.mkdir()
    live.mkdir()
    rule = "test_regr/JointEmbodiedAgentInterface/world_graph.py"
    viewer = "test_regr/JointEmbodiedAgentInterface/studio_live.py"
    decoder = "domiknows/generation/applications/hmm_dfa_buchi_decoder.py"
    for folder, version in ((training, "original"), (live, "current")):
        with zipfile.ZipFile(folder / "src.zip", "w") as archive:
            archive.writestr(rule, version)
            archive.writestr(viewer, version)
            if folder == live:
                archive.writestr(decoder, version)
    snapshot = digest(training / "src.zip")
    (training / "job.json").write_text(json.dumps(dict(
        operation="native-train", joint=True, snapshot=snapshot)))
    args = ["--checkpoint", str(training / "joint" / "epoch.pt")]
    job = dict(operation="native-live", joint=True, args=args)
    unpack_runtime(job, live)
    assert (live / "src" / rule).read_text() == "original"
    assert (live / "src" / viewer).read_text() == "current"
    assert (live / "src" / decoder).read_text() == "current"
    assert json.loads((live / "training-runtime.json").read_text())["snapshot"] == snapshot
    (training / "src.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        unpack_runtime(job, live)
    unpack_runtime(dict(job, operation="native-evaluate"), live)
    assert (live / "src" / rule).read_text() == "current"


def test_studio_dispatch_only_current_frame(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from domiknows.embodiedAgent.agent_studio import app

    monkeypatch.setattr(app, "HOME", tmp_path)
    monkeypatch.setattr(app, "DB", tmp_path / "studio.db")
    uid = "2" * 32
    job = dict(host="local", status="running", spec=dict(operation="native-live"),
               events=[dict(kind="automata", revision=2, terminal=False, choices=[{}])])
    app.save("job:" + uid, job)
    client = TestClient(app.app, headers={"x-studio": "1"})
    url = "/api/v1/automata/" + uid
    for rev, choice, status in [(1, 0, 409), (2, 1, 409), (2, 0, 200), (2, 0, 409)]:
        assert client.post(url, json=dict(revision=rev, choice=choice)).status_code == status
    assert (tmp_path / uid / "decision-2").read_text() == "0"
    rules = {"finish": "eventuallyL(did_finish('op'))"}
    job["events"][0].update(revision=3, rules=rules)
    app.save("job:" + uid, job)
    for payload, status in [({"revision": 2, "rules": rules}, 409),
                            ({"revision": 3, "rules": {}}, 422),
                            ({"revision": 3, "rules": rules, "choice": 0}, 422),
                            ({"revision": 3, "rules": rules}, 200),
                            ({"revision": 3, "choice": 0}, 409)]:
        assert client.post(url, json=payload).status_code == status
    assert json.loads((tmp_path / uid / "decision-3").read_text()) == {"rules": rules}


def test_private_unity_replays_only_confirmed_commands(tmp_path, monkeypatch):
    class Client:
        def reset(self, index):
            return True

        def environment_graph(self):
            return True, dict(nodes=[dict(id=43, class_name="faucet", states=["OFF"])])

        def render_script(self, script, **kwargs):
            assert kwargs["random_seed"] == 43 and kwargs["randomize_execution"]
            assert "episode-2" in kwargs["output_folder"]
            if len(script) == 1 and "SWITCHON" in script[0]:
                return False, "EXECUTION_GENERAL: Script is impossible to execute"
            out = Path(kwargs["output_folder"]) / "script"
            out.mkdir(parents=True)
            trace = dict(states=[dict(objects=[dict(type="faucet", power=len(script) == 2)]),
                                 dict(objects=[])])
            (out / "ss_script.json").write_text(json.dumps(trace))
            return True, None

    monkeypatch.chdir(tmp_path)
    sim = VirtualHome.__new__(VirtualHome)
    sim.client, sim.process = Client(), object()
    sim.spec = dict(episode=2, seed=43, instruction="Turn on the faucet", tl_goal="switchon(faucet_43)",
                    actions=dict(walk=["walk", "faucet_43"], power=["switchon", "faucet_43"]),
                    objects=dict(faucet_43=43), goal_states=dict(faucet_43="ON"))
    sim.bind_scene(sim.spec)
    applied, receipt = sim.execute("power")
    assert not applied and receipt["exclude"] and "impossible" in receipt["message"]
    assert sim.execute("walk")[0] and not sim.observe()[1]["success"]
    assert sim.execute("power")[0] and sim.observe()[1]["success"]
    assert sim.confirmed == ["[WALK] <faucet> (43)", "[SWITCHON] <faucet> (43)"]


@pytest.mark.parametrize("raw_closed", [True, False])
def test_lid_requires_observed_transition(tmp_path, monkeypatch, raw_closed):
    class Client:
        def reset(self, index):
            return True

        def environment_graph(self):
            return True, dict(nodes=[dict(id=37, class_name="toilet", states=["CLOSED"],
                                          prefab_name="PRE_FUR_Toilet_01")])

        def render_script(self, script, **kwargs):
            out = Path(kwargs["output_folder"]) / "script"
            out.mkdir(parents=True)
            # A walk, an ineffective open, a genuine opening, then a close.
            raw = [raw_closed, None, raw_closed, not raw_closed, raw_closed]
            states = [dict(objects=[] if value is None else [dict(type="toilet", open=value)])
                      for value in raw[:len(script) + 1]]
            (out / "ss_script.json").write_text(json.dumps(dict(states=states)))
            return True, None

    monkeypatch.chdir(tmp_path)
    sim = VirtualHome.__new__(VirtualHome)
    sim.client, sim.process = Client(), object()
    sim.spec = dict(instruction="Open lid", tl_goal="open(toilet_37)",
                    actions={a: [a, "toilet_37"] for a in ("walk", "open", "close")},
                    objects=dict(toilet_37=37), goal_states=dict(toilet_37="OPEN"))
    sim.bind_scene(sim.spec)
    for action, expected in zip(("walk", "open", "open", "close"), (False, False, True, False)):
        assert sim.execute(action)[0]
        assert sim.observe()[1]["success"] is expected


def test_instruction_grounding_masks_wrong_fruit_without_changing_scores(joint):
    from ..studio_live import _fruit_grounding

    sim = Scene(TASKS[2])
    entities = sim.context["entities"]
    calls = {"pick_apple": ("pick", dict(target_entity_name="apple")),
             "pick_pear": ("pick", dict(target_entity_name="pear")),
             "place_bowl": ("place", dict(target_container_name="bowl"))}
    blocks = _fruit_grounding("Put the pear into the bowl", entities, calls)
    assert set(blocks) == {"pick_apple"}
    assert set(_fruit_grounding("Put the apple into the bowl", entities, calls)) == {"pick_pear"}
    assert not _fruit_grounding("Put the fruit into the bowl", entities, calls)
    assert not _fruit_grounding("Put the pear into the bowl", (*entities, "Pear"), calls)
    sim.observe = lambda: (sim.context, dict(success=False, grounding_blocks=blocks))
    vocab = joint.vlabench_vocabulary
    session = LiveSession(dict(horizon=2, temporal={"place": "eventuallyL(did_place_bowl('op'))"}),
                          sim, vocab, lambda ctx: joint.dfa_for("vlabench", ctx),
                          lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    frame = session.frame(0)
    assert frame["plan"] == ["pick_pear", "place_bowl"]
    assert frame["choices"][0]["probability"] > 0
    assert frame["choices"][0]["conditional"] == 0
    session.decide(frame, 0)
    assert not sim.calls and not session.prefix


def test_impossible_command_only_blocks_current_prefix(joint):
    sim = Scene(TASKS[0])
    sim.execute = lambda name: (name == "open_cabinet" or bool(session.prefix),
                                dict(exclude=True, reason="impossible"))
    vocab = joint.eai_vocabulary
    session = LiveSession(dict(horizon=2, temporal={"power": "eventuallyL(did_switch_light('op'))"}),
                          sim, vocab, lambda ctx: joint.dfa_for("eai", ctx),
                          lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    frame = session.frame(0)
    assert frame["plan"] == ["switch_light"]
    session.decide(frame, 1)
    retry = session.frame(1)
    assert retry["choices"][1]["conditional"] == 0
    assert retry["plan"][-1] == "switch_light" and len(retry["plan"]) == 2
    session.decide(retry, 0)
    after_walk = session.frame(2)
    assert after_walk["choices"][1]["conditional"] > 0
    assert after_walk["plan"] == ["switch_light"]


def test_joint_suite_counts_recovery_and_errors(monkeypatch, joint):
    from .. import studio_live

    calls = []

    class Painting(Scene):
        def __init__(self, spec):
            super().__init__(TASKS[3])
            self.seed = spec["seed"]
            self.actions.pop("pick_button1")
            if self.seed == 44:
                raise RuntimeError("Scene unavailable")

        def observe(self):
            return self.context, dict(success=self.seed == 42 and self.version == 2)

        def execute(self, name):
            assert name != "press_table"
            self.version += 1
            calls.append((self.seed, name))
            return self.version == 2, "test"

        def close(self):
            calls.append((self.seed, "close"))

    monkeypatch.setattr(studio_live, "VLABench", Painting)
    planner = SimpleNamespace(sequence_logits=lambda domain, ctx, row:
                              torch.zeros((*row.shape, joint.vlabench_vocabulary.label_count)))
    task = dict(domain="vlabench", task="select_painting", horizon=1, temporal={
        "select": "eventuallyL(orL(did_press_button1('op'),did_press_button2('op')))"})
    suite = dict(tasks=[task], seeds=[42, 43, 44])
    events = []
    studio_live.verify_suite(suite, joint, planner, lambda kind, **data: events.append((kind, data)))
    rows = [r for kind, r in events if kind == "episode"]
    assert [r["outcome"] for r in rows] == ["success", "failed", "error"]
    assert rows[0]["replans"] == 1 and rows[0]["failures"] == 1
    assert "DFA" in rows[0]["violation"]
    assert rows[1]["stop"] and not rows[1]["goal"]
    assert [seed for seed, name in calls if name == "close"] == [42, 43]
    assert events[-1][1]["rates"][-1] == dict(domain="overall", successes=1, total=3, errors=1,
                                              goals=1, violations=0, replans=2)
    with pytest.raises(ValueError):
        studio_live.verify_suite(dict(suite, seeds=[42, 42]), joint, planner, None)


@pytest.mark.parametrize("constrained", [False, True])
def test_guard_audit_does_not_filter_unconstrained_plans(joint, constrained):
    sim = Scene(TASKS[3])
    sim.actions = {k: v for k, v in sim.actions.items() if k.startswith("press_button")}
    vocab = joint.vlabench_vocabulary
    preferred = vocab.label_for_token(sim.actions["press_button2"][-1])

    def logits(ctx, row):
        scores = torch.zeros((*row.shape, vocab.label_count))
        scores[..., preferred] = 4
        return scores

    session = LiveSession(dict(horizon=1, temporal={
        "guard": "alwaysL(notL(did_press_button2('op')))"}),
        sim, vocab, lambda ctx: joint.dfa_for("vlabench", ctx), logits, constraints=constrained)
    frame = session.frame(0)
    choice = frame["choices"][1]
    assert "Büchi" in choice["audit"]
    assert bool(choice["blocked"]) == constrained
    assert (choice["conditional"] == 0) == constrained
    assert frame["plan"] == ["press_button1" if constrained else "press_button2"]
    session.decide(frame, 1)
    assert sim.calls == ([] if constrained else ["press_button2"])
    if not constrained:
        assert not session.frame(1)["stop"]


def test_fixed_plan_stops_on_first_failed_command(joint):
    from ..studio_live import verify_episode

    sim = Scene(TASKS[3])
    sim.applied = False
    vocab = joint.vlabench_vocabulary
    session = LiveSession(dict(horizon=1, temporal={"goal": "eventuallyL(did_press_button1('op'))"}),
                          sim, vocab, lambda ctx: joint.dfa_for("vlabench", ctx),
                          lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)), replanning=False)
    original = session.plan
    calls = []

    def once():
        calls.append(True)
        return original()

    session.plan = once
    record = dict(index=0, attempts=[], failures=0, replans=0)
    verify_episode(session, record, lambda *args, **kwargs: None)
    assert len(calls) == 1 and sim.calls == ["press_button1"]
    assert record["failures"] == 1 and record["replans"] == 0 and record["outcome"] == "failed"


@pytest.mark.parametrize("direct", [True, False])
def test_liveness_beam_finds_rare_route(direct):
    # Three high-scoring paths can never reach a legal stop. The fourth
    # either visits a set immediately or is an unmarked prerequisite.
    scene = Scene(TASKS[0])
    scene.actions = {k: [k] for k in ("a", "b", "c", "rare", "finish")}
    vocab = SimpleNamespace(eos_label=5, label_count=6,
                            label_for_token=list(scene.actions).index)
    policy = SimpleNamespace(start_state=(), step=lambda state, label: state + (label,),
                             is_accepting=lambda state: state == (3, 4, 5))
    rules = {"finish": "recursL(did_finish('op'))", "order": "alwaysL(notL(did_c('op')))"}
    # Keep four possible first moves including the distractor finish.
    if direct:
        rules["access"] = "recursL(did_rare('op'))"
    session = LiveSession(dict(horizon=2, temporal=rules), scene, vocab, lambda _: policy,
                          lambda ctx, row: torch.tensor([5., 4., 3., -15., 2., 1.]).expand(*row.shape, 6))
    frame = session.frame(0)
    assert frame["plan"] == ["rare", "finish"]
    assert frame["planning"]["recovered"] is (not direct)
    assert frame["planning"]["decoder"] == "HMMDFABuchiDecoder"
    assert bool(frame["planning"]["reopened"]) is (not direct)
    assert not frame["acceptance"]["witnesses"] and not scene.calls
    assert frame["choices"][2]["conditional"] == 0
    session.replanning = False
    assert session.plan() == (["rare", "finish"] if direct else [])
    session.liveness = False
    baseline = session.frame(1)
    assert baseline["plan"] == []
    assert baseline["choices"] == frame["choices"]
    assert baseline["acceptance"] == frame["acceptance"]
    assert baseline["planning"]["reopened"] == 0
    assert not baseline["planning"]["liveness"] and not baseline["planning"]["replanning"]


def test_pick_hmm_expands_without_changing_shared_template():
    from ..studio_live import expand_pick_hmm

    template = dict(symbols=["pick","place","forbidden"], emission=[[.9,.09,.01],[.09,.90,.01]])
    for n in (3, 4, 6, 7):
        names = [f"pick_{i}" for i in range(n)]
        result = expand_pick_hmm(template, names)
        assert result["symbols"] == names + ["place","forbidden"]
        for before, after in zip(template["emission"], result["emission"]):
            assert after[:-2] == pytest.approx([before[0]/n] * n)
            assert after[-2:] == before[-2:] and sum(after) == pytest.approx(1.)
    assert template["symbols"] == ["pick","place","forbidden"]


@pytest.mark.parametrize("index", [0, 2])
def test_shared_decoder_scores_actions_once_and_all_checkpoint_labels(joint, index, monkeypatch):
    from domiknows.generation import HMMDFABuchiDecoder

    task = TASKS[index]
    scene = Scene(task)
    first, second, *_ = scene.actions
    vocab = getattr(joint, task[0] + "_vocabulary")
    spec = dict(horizon=2, temporal={
        "first": f"recursL(did_{first}('op'))", "second": f"recursL(did_{second}('op'))"},
        hmm=dict(symbols=list(scene.actions), initial=[1., 0.],
                 transition=[[.25, .75], [.5, .5]], emission=[[.8, .2, 0., 0.], [0., 1., 0., 0.]]))
    session = LiveSession(spec, scene, vocab, lambda ctx: joint.dfa_for(task[0], ctx),
                          lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    decode = HMMDFABuchiDecoder.decode_actions
    starts = []

    def observe(**kwargs):
        starts.append(kwargs["start"])
        return decode(**kwargs)

    monkeypatch.setattr(HMMDFABuchiDecoder, "decode_actions", staticmethod(observe))
    frame = session.frame(0)
    assert len(starts) == 1 and not starts[0].prefix
    assert frame["plan"] == [first, second]
    # Sum over the intermediate hidden state, with a single EOS checkpoint label.
    n = len(scene.actions[first]) + len(scene.actions[second]) + 1
    expected = math.log(.8 * (.25 * .2 + .75)) - n * math.log(vocab.label_count)
    assert frame["planning"]["score"] == pytest.approx(expected)
    assert not scene.calls and not session.history
    session.decide(frame, 0)
    mid = session.frame(1)
    assert mid["plan"] == [second] and len(starts) == 2
    assert starts[-1].prefix == session.labels[first]
    assert starts[-1].belief.tolist() == pytest.approx([.25, .75])
    assert starts[-1].visited == {"first"}


def test_transient_recovery_tracks_evidence_and_reload(joint, tmp_path):
    scene = Scene(TASKS[3])
    first, second, *_ = scene.actions
    scene.applied = False
    facts = {"changed": False}
    scene.observe = lambda: (scene.context, dict(success=False, facts=dict(facts)))
    vocab = joint.vlabench_vocabulary
    def create():
        return LiveSession(dict(horizon=1, temporal={
            "select": f"recursL(orL(did_{first}('op'),did_{second}('op')))"}),
            scene, vocab, lambda ctx: joint.dfa_for("vlabench", ctx),
            lambda ctx, row: torch.zeros((*row.shape, vocab.label_count)))
    session = create()
    initial = session.frame(0)
    action, = initial["plan"]
    i = list(scene.actions).index(action)
    session.decide(initial, i)
    retry = session.frame(1)
    assert retry["plan"] and retry["plan"] != initial["plan"]
    assert retry["state"] == initial["state"] and not retry["history"]
    assert retry["planning"]["failures"] == {action: 1}
    session.decide(retry, i)
    path = tmp_path / "recovery.json"
    session.save_state(path, "recovery", 2)
    restored = create()
    restored.restore_state(path, "recovery", 2)
    limited = restored.frame(3)
    assert "Retry limit" in limited["choices"][i]["blocked"]
    assert limited["choices"][i]["conditional"] == 0
    assert limited["acceptance"] == initial["acceptance"]
    restored.decide(limited, -1)
    assert restored.frame(4)["planning"]["excluded"] == [action]
    facts["changed"] = True
    restored.decide(restored.frame(4), -1)
    assert not restored.frame(5)["choices"][i]["blocked"]
    assert scene.calls == [action, action]


def test_suite_pick_preserves_obstacle_observation(monkeypatch):
    import sys
    from ..studio_live import VLABench

    cloud = object()
    sim = VLABench.__new__(VLABench)
    sim.spec = dict(episode=7, task="select_mahjong")
    sim.calls = {"pick_0": ("pick", dict(target_entity_name="1_man"))}
    sim.env = SimpleNamespace(physics=object(), get_observation=lambda: {"masked_point_cloud": cloud},
                              task=SimpleNamespace(should_terminate_episode=lambda physics: False))

    def pick(env, target_entity_name):
        assert target_entity_name == "1_man"
        assert env.get_observation()["masked_point_cloud"] is cloud
        return [], [], True, False

    monkeypatch.setitem(sys.modules, "VLABench.utils.skill_lib", SimpleNamespace(SkillLib=SimpleNamespace(pick=pick)))
    assert sim.execute("pick_0")[0]
