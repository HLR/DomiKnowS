"""Validate actual hidden-state runs returned to the Studio timeline."""
import pytest
from fastapi.testclient import TestClient

from domiknows.embodiedAgent.agent_studio.app import app

client = TestClient(app, headers={"x-studio": "1"})
model = dict(symbols=["x"], initial=[1, 0], transition=[[0, 1], [1, 0]],
             emission=[[1], [1]], accepting=[1], prefix=[], loop=["x"])


def analyze(**changes):
    response = client.post("/api/v1/lasso", json={**model, **changes})
    assert response.status_code == 200, response.text
    return response.json()


def test_period_two_hidden_cycle_for_one_symbol():
    result = analyze()
    assert result["accepted"]
    assert result["witnesses"] == [dict(lead=[-1, 0, 1], cycle=[1, 0, 1], phase=0)]


def test_generalized_witness_must_leave_the_shortest_cycle():
    result = analyze(accepting=None, accepting_sets=[[0], [1]], transition=[[.5, .5], [1, 0]])
    assert result["accepted"]
    assert result["witnesses"][0]["cycle"] == [0, 1, 0]
    split = analyze(accepting=None, accepting_sets=[[0], [1]], initial=[.5, .5],
                    transition=[[1, 0], [0, 1]])
    assert not split["accepted"] and len(split["witnesses"]) == 2
    assert analyze(accepting=None, accepting_sets=[])["accepted"]
    assert not analyze(accepting=None, accepting_sets=[[]])["accepted"]
    assert client.post("/api/v1/lasso", json={**model, "accepting_sets": [[0]]}).status_code == 422


def test_transient_accepting_prefix_and_dead_loop():
    result = analyze(prefix=["x"], accepting=[0], transition=[[0, 1], [0, 1]])
    assert not result["accepted"]
    assert result["witnesses"] == [dict(lead=[-1, 0, 1], cycle=[1, 1], phase=0)]
    dead = analyze(symbols=["x", "y"], emission=[[1, 0], [1, 0]], loop=["x", "y"])
    assert not dead["accepted"] and not dead["witnesses"]


def test_multiple_components_only_show_reachable_accepting_cycles():
    result = analyze(initial=[.999, .001], transition=[[1, 0], [0, 1]],
                     accepting=[0, 1], prefix=["x"], loop=["x", "x"])
    assert len(result["witnesses"]) == 2
    for i, witness in enumerate(result["witnesses"]):
        assert witness["lead"] == [-1, i]
        assert witness["cycle"] == [i, i, i]
    assert not analyze(transition=[[1, 0], [0, 1]])["accepted"]


def test_witness_respects_emissions_and_loop_phase():
    result = analyze(symbols=["a", "b"], emission=[[1, 0], [0, 1]], loop=["a", "b"])
    assert result["accepted"]
    w, = result["witnesses"]
    assert w["lead"] == [-1, 0, 1] and w["phase"] == 0
    assert w["cycle"] == [1, 0, 1]
    assert {"source": -1, "symbol": "b", "target": 1} not in result["edges"]


@pytest.mark.parametrize("changes", [dict(loop=[]), dict(loop=["unknown"]), dict(initial=[1,1]),
                                     dict(accepting=[-1]), dict(emission=[[1]]), dict(loop=["x"]*13)])
def test_bad_input(changes):
    assert client.post("/api/v1/lasso", json={**model, **changes}).status_code == 422


def temporal(rules, **changes):
    task = dict(events={s: dict(p=s == "pick", r=s == "release", i=s == "inspect")
                        for s in ("pick", "release", "inspect")},
                prefix=["pick"], loop=["release", "inspect", "pick"], rules=rules)
    return client.post("/api/v1/lasso/temporal", json={**task, **changes})


def test_temporal_editor_exposes_obligations_and_cycle():
    response = temporal({"unload": "responseL(p('op'), r('op'))", "visit": "recursL(i('op'))"})
    assert response.status_code == 200
    data = response.json()
    states, trace, entry = data["states"], data["trace"], data["entry"]
    assert data["accepted"] and entry == 1
    assert len(trace) == entry + 3
    assert states[trace[1]["state"]]["pending"] == ["unload"]
    assert states[trace[2]["state"]]["pending"] == []
    assert states[trace[2]["state"]]["owed"] == ["visit"]
    assert states[trace[3]["state"]]["accepting"]
    for frame, following in zip(trace, trace[1:] + [trace[entry]]):
        assert states[frame["state"]]["targets"][frame["symbol"]] == following["state"]


def test_rule_edit_distinguishes_blocked_edges_and_unsatisfied_recurrence():
    rejected = temporal({"visit": "recursL(andL(i('op'), p('op')))"}).json()
    assert not rejected["accepted"] and rejected["entry"] == 1
    assert len(rejected["trace"]) == 4  # One state, three distinct loop positions
    assert rejected["states"][0]["owed"] == ["visit"]
    blocked = temporal({"safe": "alwaysL(notL(r('op')))"}).json()
    assert not blocked["accepted"] and blocked["entry"] is None
    assert blocked["trace"][-1]["symbol"] == "release"
    assert blocked["states"][0]["targets"]["release"] is None
    immediate = temporal({"safe": "alwaysL(notL(p('op')))"}).json()
    assert immediate["entry"] is None and len(immediate["trace"]) == 1


@pytest.mark.parametrize("changes", [dict(loop=[]), dict(loop=["unknown"]),
                                     dict(events={"pick":{"p":1}}),dict(prefix=["bad"])])
def test_temporal_editor_rejects_bad_evidence(changes):
    assert temporal({"first": "eventuallyL(p('op'))"}, **changes).status_code == 422


def test_temporal_editor_rejects_unknown_guard():
    assert temporal({"bad": "eventuallyL(unknown('op'))"}).status_code == 422
