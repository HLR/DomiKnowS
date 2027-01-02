import math
from pathlib import Path

import pytest

from domiknows.embodiedAgent import EmbodiedAgent, compile_temporal_constraints, compile_temporal_graph
from domiknows.embodiedAgent.execution import NoPlan
from domiknows.embodiedAgent.registry import default_registry
from domiknows.generation import DFA, DiscreteHMM, PredicateBinding
from domiknows.graph import Concept, Graph
from domiknows.graph.logicalConstrain import ifL


def test_delivery_replay_tracks_verified_product_edges(tmp_path):
    from domiknows.embodiedAgent.examples.temporal_delivery import run_delivery
    from domiknows.embodiedAgent.examples.delivery_replay import write_viewer
    trace = run_delivery()
    steps = trace["steps"]
    assert [s["action"] for s in steps] == ["inspect", "pick", "release"]
    assert [s["after"]["pending"] for s in steps] == [[], ["unload"], []]
    assert [s["after"]["complete"] for s in steps] == [False, False, True]
    assert steps[0]["before"]["dfa"] == 0 and steps[0]["after"]["dfa"] == 1
    assert steps[0]["after"]["accepting"]
    assert steps[1]["after"]["facts"]["holding"]
    assert steps[2]["after"]["facts"]["delivered"]
    assert steps[2]["after"]["owed"] == ["inspect_round"]
    assert steps[2]["after"]["likelihood"] == pytest.approx(.027775)
    assert trace["dfa"][0]["targets"]["pick"] is None
    assert trace["dfa"][1]["accepting"]
    assert trace["monitor"][0]["targets"]["wait"] != trace["monitor"][0]["targets"]["inspect"]
    for i, step in enumerate(steps):
        for component in ("dfa", "monitor"):
            src = trace[component][step["before"][component]]
            assert src["targets"][step["action"]] == step["after"][component]
        monitor = trace["monitor"][step["after"]["monitor"]]
        for key in ("pending", "owed", "accepting"):
            assert monitor[key] == step["after"][key]
        for k, prior in enumerate(step["before"]["belief"]):
            for j, transition in enumerate(trace["transitions"][k]):
                assert step["flow"][k][j] == pytest.approx(prior * step["emission"][k] * transition)
        if i:
            assert step["before"] == steps[i-1]["after"]
        assert sum(c["conditional"] for c in step["choices"]) == pytest.approx(1)
        assert sum(map(sum, step["flow"])) == pytest.approx(step["probability"])
        for j, p in enumerate(step["after"]["belief"]):
            assert sum(row[j] for row in step["flow"]) / step["probability"] == pytest.approx(p)
    pick = next(c for c in steps[0]["choices"] if c["action"] == "pick")
    assert pick["blocked"] == "action DFA" and pick["conditional"] == 0
    tree = trace["branches"]
    assert tree[""]["plan"] == ["inspect", "pick", "release"]
    assert tree["1"]["choices"][2]["unsafe"] == "temporal violation"
    assert tree["12"]["state"]["pending"] == ["unload"]
    assert tree["12"]["plan"] == ["release"]
    assert tree["000"]["plan"] is None
    # Check every offered suffix against exhaustive enumeration of all
    # successful descendants, including prefixes that cannot finish.
    for path, node in tree.items():
        assert node["state"]["complete"] == (node["stop"] == "accepted")
        for choice in node["choices"]:
            if choice["blocked"]:
                assert choice["target"] is None and choice["conditional"] == 0
                continue
            child = tree[choice["target"]]["state"]
            assert child["belief"] == pytest.approx(choice["prediction"])
            assert child["dfa"] == choice["dfa"] and child["monitor"] == choice["monitor"]
            assert child["likelihood"] == pytest.approx(node["state"]["likelihood"] * choice["probability"])
        completions = [v["state"]["likelihood"] for k, v in tree.items()
                       if k.startswith(path) and v["state"]["complete"]]
        if not completions:
            assert node["plan"] is None
            continue
        end = node
        for action in node["plan"]:
            end = tree[next(c["target"] for c in end["choices"] if c["action"] == action)]
        assert end["state"]["complete"]
        assert end["state"]["likelihood"] == pytest.approx(max(completions))
    path = tmp_path / "delivery.html"
    write_viewer(path, trace)
    assert "/*DELIVERY*/" not in path.read_text(encoding="utf-8")


def test_native_graph_lasso():
    with Graph("temporal_graph_test") as graph:
        root = Concept(name="operation")
        moving = root(name="moving")
        clear = root(name="clear")
        ifL(moving("op"), clear("op"), name="safe")
    program = compile_temporal_graph(graph, [PredicateBinding(moving, "moving", "motion"),
                                             PredicateBinding(clear, "clear", "motion")],
                                     {"safety": "alwaysL(safe)"})
    ok = dict(moving=False, clear=False)
    bad = dict(moving=True, clear=False)
    assert program.accepts_lasso([], [ok])
    assert not program.accepts_lasso([bad], [ok])
    assert not program.accepts_lasso([], [ok, bad])
    agent = EmbodiedAgent.from_config(dict(
        predicates=["moving", "clear"], executor="symbolic", max_tokens=1,
        actions={"drive": {"effects": {"moving": True}}}, goal={"moving": True}))
    with agent.episode(ok, temporal_program=program) as ep:
        with pytest.raises(NoPlan):
            ep.plan()
    with agent.episode(dict(moving=False, clear=True), temporal_program=program) as ep:
        assert ep.execute(ep.plan()).status == "completed"


def test_recurring_and_response_are_infinite_trace_properties():
    program = compile_temporal_constraints({
        "visit_a": "alwaysL(eventuallyL(a('op')))",
        "visit_b": "recursL(b('op'))",
        "release": "alwaysL(ifL(a('op'), eventuallyL(c('op'))))",
    }, {"a", "b", "c"})
    a = dict(a=True, b=False, c=False)
    b = dict(a=False, b=True, c=False)
    c = dict(a=False, b=False, c=True)
    assert program.accepts_lasso([], [a, b, c])
    assert not program.accepts_lasso([a, b, c], [c])
    assert not program.accepts_lasso([c], [a, b])
    with pytest.raises(ValueError, match="evidence"):
        program.symbol({"a": True})


def test_next_until_and_strong_eventually():
    a, b = dict(a=True, b=False), dict(a=False, b=True)
    neither = dict(a=False, b=False)
    program = compile_temporal_constraints({"first": "untilL(a('x'), b('x'))",
                                            "edge": "nextL(a('x'), b('x'))"}, {"a", "b"})
    assert program.accepts_lasso([a], [b, neither])
    assert not program.accepts_lasso([neither], [b])
    assert not program.accepts_lasso([b, a], [neither])
    assert not program.accepts_lasso([], [a])
    with pytest.raises(ValueError):
        compile_temporal_constraints({"bad": "alwaysL(unknown('x'))"}, {"a"})


def make_agent(**overrides):
    cfg = dict(actions={"wait": {}, "pick": {}, "drop": {}, "inspect": {}},
               executor="symbolic", max_tokens=4,
               temporal={"pick": "eventuallyL(did_pick('op'))",
                         "release": "responseL(did_pick('op'), did_drop('op'))",
                         "inspect": "recursL(did_inspect('op'))"})
    return EmbodiedAgent.from_config({**cfg, **overrides})


def test_generalized_recurrence_accumulates_separate_action_visits():
    agent = EmbodiedAgent.from_config(dict(actions={"pick": {}, "drop": {}},
                                           executor="symbolic", max_tokens=2))
    rules = {"picked": "recursL(did_pick('op'))", "dropped": "recursL(did_drop('op'))"}
    program = compile_temporal_constraints(rules, ["did_pick", "did_drop"], generalized=True)
    with agent.episode({}, temporal_program=program) as ep:
        plan = (dict(name="pick", params={}), dict(name="drop", params={}))
        assert not ep.validate(plan[:1]).accepted
        assert not ep.validate(plan[:1] * 2).accepted
        assert ep.validate(plan).accepted
        assert ep.plan() == plan
        assert not ep.validate(()).accepted  # search and replay are speculative
        assert ep.step(plan).status == "advanced"
        assert ep.plan() == plan[1:]
        assert ep.step().status == "completed"


def test_generalized_sensor_visits_persist_across_separate_readings():
    agent = EmbodiedAgent.from_config(dict(actions={"wait": {}}, executor="symbolic",
                                           predicates=["left", "right"]))
    program = compile_temporal_constraints(
        {"a": "recursL(left('op'))", "b": "recursL(right('op'))"},
        ["left", "right"], generalized=True)
    with agent.episode({"left": False, "right": False}, temporal_program=program) as ep:
        ep.update_observation({"left": True, "right": False})
        assert not ep.validate(()).accepted
        ep.update_observation({"left": False, "right": True})
        assert ep.validate(()).accepted
        assert ep.product.state.steps == 0


def test_joint_search_hmm_ranking_and_confirmed_dispatch():
    agent = make_agent()
    alphabet = ("wait", "pick", "drop", "inspect")
    # The DFA forbids dropping before picking. The temporal monitor also
    # requires a later drop and an inspection before the finite episode ends.
    edges = {(s, x): s for s in (0, 1) for x in alphabet}
    del edges[0, "drop"]
    edges[0, "pick"] = 1
    dfa = DFA(frozenset({0, 1}), frozenset(alphabet), edges, 0, frozenset({1}))
    hmm = DiscreteHMM([[0, 1], [0, 1]], [[.5, .4, 0, .1], [.25, .01, .34, .4]],
                      [1, 0], symbols=alphabet)
    with agent.episode({}, hmm=hmm, action_dfa=dfa) as ep:
        plan = ep.plan()
        names = [a["name"] for a in plan]
        assert names[0] == "pick" and sorted(names) == ["drop", "inspect", "pick"]
        assert math.exp(ep.product.last_plan[-1].log_probability) == pytest.approx(.4*.34*.4)
        assert not ep.validate(plan[:1]).accepted
        assert not ep.validate([dict(name="drop", params={}), *plan]).accepted
        assert ep.validate(plan).accepted and ep.product.state.steps == 0
        assert ep.execute(plan).status == "completed"
        assert ep.product.history[1].temporal.pending == {"release"}
        assert ep.product.state == ep.product.last_plan[-1]
    with agent.episode({}, hmm=hmm, action_dfa=dfa) as ep:
        assert ep.product.state.steps == 0


def test_step_persists_product_between_observations():
    agent = make_agent()
    alphabet = ("wait", "pick", "drop", "inspect")
    hmm = DiscreteHMM([[0, 1], [0, 1]], [[.5, .4, 0, .1], [.25, .01, .34, .4]],
                      [1, 0], symbols=alphabet)
    edges = {(s, x): s for s in (0, 1) for x in alphabet}
    edges[0, "pick"] = 1
    dfa = DFA(frozenset({0, 1}), frozenset(alphabet), edges, 0, frozenset({1}))
    with agent.episode({}, hmm=hmm, action_dfa=dfa) as ep:
        assert ep.step().status == "advanced"
        state = ep.product.state
        assert state.steps == state.dfa == ep.completed == 1
        assert state.belief == (0., 1.) and state.temporal.pending == {"release"}
        suffix = ep.plan()
        assert ep.product.state is state
        assert ep.step(suffix).status == "advanced"
        assert ep.step().status == "completed"
        assert ep.completed == 3 and len(ep.product.history) == 4
        assert not ep.product.state.temporal.pending
        assert math.exp(ep.product.state.log_probability) == pytest.approx(.4*.34*.4)
        with pytest.raises(RuntimeError):
            ep.step()


def test_failed_dispatch_cannot_clear_obligation_and_replanning_uses_observations():
    registry = default_registry()
    def execute(ep, action):
        return {"ready": action["name"] == "repair"}
    registry.register("executor", "observed", execute)
    cfg = dict(predicates=["ready"], actions={"check": {}, "repair": {"effects": {"ready": True}}},
               temporal={"check": "eventuallyL(did_check('op'))", "done": "eventuallyL(ready('op'))"},
               executor="observed", max_tokens=2)
    agent = EmbodiedAgent.from_config(cfg, registry=registry)
    with agent.episode({"ready": True}) as ep:
        plan = ep.plan()
        assert len(plan) == 1
        outcome = ep.execute(plan)
        assert outcome.status == "completed" and outcome.completed == 2
        assert outcome.attempts and ep.product.history[1].temporal.pending == {"done"}
        assert not ep.product.state.temporal.pending
    registry.register("executor", "wrong", lambda ep, action: {"ready": False})
    agent = EmbodiedAgent.from_config({**cfg, "executor": "wrong"}, registry=registry)
    with agent.episode({"ready": False}) as ep:
        assert ep.execute(ep.plan()).status == "escalated"
        assert "done" in ep.product.state.temporal.pending


def test_external_observation_can_discharge_or_violate_without_a_token():
    agent = make_agent(predicates=["clear", "done"], temporal={
        "done": "eventuallyL(done('op'))", "safe": "alwaysL(clear('op'))"})
    with agent.episode({"clear": True, "done": False}) as ep:
        assert ep.update_observation({"clear": True, "done": True}).accepted
        assert ep.product.state.steps == 0 and ep.validate(()).accepted
        assert not ep.update_observation({"clear": False, "done": True}).accepted
        assert not ep.validate(()).accepted
        with pytest.raises(NoPlan):
            ep.plan()


def test_impossible_horizon_and_limits():
    with make_agent(max_tokens=2).episode({}) as ep:
        with pytest.raises(NoPlan):
            ep.plan()
    with make_agent().episode({}, product_search_limit=1) as ep:
        with pytest.raises(NoPlan, match="limit"):
            ep.plan()


def test_observed_violation_stops_dispatch_before_suffix():
    executed = []
    def observe(ep, action):
        executed.append(action["name"])
        return {"clear": False}
    registry = default_registry().register("executor", "observed", observe)
    agent = EmbodiedAgent.from_config(dict(
        predicates=["clear"], executor="observed", max_tokens=2,
        actions={"check": {}, "drive": {}},
        temporal={"safe": "alwaysL(clear('op'))", "visit": "eventuallyL(did_drive('op'))"}),
        registry=registry)
    with agent.episode({"clear": True}) as ep:
        plan = [dict(name=name, params={}) for name in ("check", "drive")]
        assert ep.validate(plan).accepted
        outcome = ep.execute(plan)
        assert outcome.status == "escalated" and outcome.verdict.reason == "temporal violation"
        assert executed == ["check"]
    with agent.episode({}) as ep:
        with pytest.raises(NoPlan, match="evidence"):
            ep.plan()


def test_registered_domain_uses_bound_dfa_and_temporal_labels():
    class Domain:
        def bind(self, ep):
            return DFA(frozenset({0, 1}), frozenset({0, 1}), {(0, 0): 0, (0, 1): 1}, 0, frozenset({1}))
    registry = default_registry().register("domain", "tiny", lambda cfg: Domain())
    cfg = dict(extends="tiny", temporal_labels={"inspect": 0},
               temporal={"inspect": "recursL(did_inspect('op'))"}, max_tokens=3)
    agent = EmbodiedAgent.from_config(cfg, registry=registry)
    hmm = DiscreteHMM([[1]], [[.1, .9]], [1], symbols=[0, 1])
    with agent.episode({}, hmm=hmm) as ep:
        assert ep.plan() == (0, 1)
        assert ep.product.last_plan[-1].domain_state == 1
        assert not ep.validate([1]).accepted
        assert not ep.validate([0]).accepted
        assert ep.validate([0, 1]).accepted
    result = agent.replay({}, [1], hmm=hmm)
    assert result["benchmark"].accepted and not result["selected"].accepted


def test_head_snapshot_and_zero_support():
    from domiknows.generation import HMMGenerationHead
    agent = make_agent(actions={"inspect": {}, "skip": {}},
                       temporal={"inspect": "recursL(did_inspect('op'))"}, max_tokens=1)
    hmm = DiscreteHMM([[1]], [[.2, .8]], [1], symbols=[0, 1])
    head = HMMGenerationHead(model=hmm)
    with agent.episode({}, hmm=head, hmm_labels={"inspect": 0, "skip": 1}) as ep:
        assert ep.plan()[0]["name"] == "inspect"
        assert math.exp(ep.product.last_plan[0].log_probability) == pytest.approx(.2)
    zero = DiscreteHMM([[1]], [[0, 1]], [1], symbols=["inspect", "skip"])
    with agent.episode({}, hmm=zero) as ep:
        with pytest.raises(NoPlan):
            ep.plan()


def test_repeated_triggers_and_alternating_obligations():
    program = compile_temporal_constraints({"ab": "responseL(a('op'), b('op'))",
                                            "ba": "responseL(b('op'), a('op'))"}, {"a", "b"})
    a, b = dict(a=True, b=False), dict(a=False, b=True)
    assert program.accepts_lasso([], [a, b])
    assert not program.accepts_lasso([b, a], [a])


def test_existing_cabinet_guards_still_apply():
    source = Path(__file__).parents[2] / "domiknows/embodiedAgent/examples/cabinet.yaml"
    from domiknows.embodiedAgent.config import load
    cfg = dict(load(source), max_tokens=3, temporal={"stored": "eventuallyL(stored('op'))"})
    agent = EmbodiedAgent.from_config(cfg)
    facts = dict(opened=False, stored=False, allowed=True, transferring=True)
    with agent.episode(facts) as ep:
        assert ep.execute(ep.plan()).status == "completed"
    with agent.episode({**facts, "allowed": False}) as ep:
        with pytest.raises(NoPlan):
            ep.plan()
