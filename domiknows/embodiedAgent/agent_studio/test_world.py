"""Semantic cases independent of the planner and generated traces."""

from pathlib import Path

import pytest
import yaml

from domiknows.embodiedAgent.agent import EmbodiedAgent
from domiknows.embodiedAgent.execution import NoPlan


def cabinet(**world):
    cfg = yaml.safe_load(
        (Path(__file__).parents[1] / "examples/cabinet.yaml").read_text()
    )
    if world:
        cfg["world"] = world
    return EmbodiedAgent.from_config(cfg)


def observation(**fields):
    return dict(opened=False, stored=False, transferring=True, **fields)


def test_cabinet():
    agent = cabinet()
    with agent.episode(observation(allowed=True)) as ep:
        assert ep.plan() == (
            {"name": "open", "params": {}},
            {"name": "insert", "params": {"destination": "cabinet"}},
        )
        assert not ep.transition(
            {"name": "insert", "params": {"destination": "cabinet"}},
            ep.facts,
            0,
            "dispatch",
        )[0].accepted
    with agent.episode(observation(allowed=False)) as ep, pytest.raises(NoPlan):
        ep.plan()


def test_profile_conflict():
    profiles = {
        "house": {"cabinet_permission": True},
        "sim": {"cabinet_permission": False},
    }
    settings = {"profiles": profiles, "use": ["sim", "house"]}
    with pytest.raises(ValueError, match="conflict"):
        cabinet(**settings)
    for strategy, accepted in [("priority", True), ("strict", False)]:
        with cabinet(**settings, strategy=strategy).episode(
            observation(allowed=False)
        ) as ep:
            assert (
                ep.transition(
                    {"name": "insert", "params": {"destination": "cabinet"}},
                    dict(ep.facts, opened=True),
                    1,
                    "dispatch",
                )[0].accepted
                == accepted
            )
    with cabinet(**settings, overrides={"cabinet_permission": False}).episode(
        observation(allowed=False)
    ) as ep:
        assert len(ep.plan()) == 2


def test_missing_permission():
    for policy, accepted in [("warn", True), ("block", False)]:
        with cabinet(evidence={"cabinet_permission@dispatch": policy}).episode(
            observation()
        ) as ep:
            v, _ = ep.transition(
                {"name": "insert", "params": {"destination": "cabinet"}},
                dict(ep.facts, opened=True),
                1,
                "dispatch",
            )
            assert v.accepted == accepted
            assert v.checks[-1]["status"] == "unknown"


def test_service_and_scene(tmp_path, monkeypatch):
    from domiknows.embodiedAgent.reasoning import local, reason

    monkeypatch.setenv("STUDIO_HOME", str(tmp_path))
    monkeypatch.delenv("RDFSHARP_ENDPOINT", raising=False)
    assert local() == local()
    agent = cabinet(
        classes={"MedicineCabinet": "Cabinet"},
        bindings={"allowed": ["chest", "Container"]},
    )
    scene = {
        "objects": {"chest": "MedicineCabinet", "pill": "Medicine"},
        "relations": [["pill", "inside", "chest"]],
    }
    with agent.episode(observation(), scene=scene) as ep:
        assert ep.facts["allowed"] is True
        assert len(ep.plan()) == 2
    assert ["chest", "contains", "pill"] in agent.world.scene(scene)["facts"]
    other = cabinet(
        classes={"MedicineCabinet": "Cabinet"}, overrides={"containment": False}
    )
    assert ["chest", "contains", "pill"] not in other.world.scene(scene)["facts"]
    assert (
        reason([["disjoint", "A", "B"], ["type", "x", "A"], ["type", "x", "B"]])[
            "status"
        ]
        == "inconsistent"
    )


def test_real_graph():
    world = cabinet(classes={"MedicineCabinet": "Cabinet"}).world
    _graph, terms, vocab = world.graph()
    assert terms["MedicineCabinet"]._out["is_a"][0].dst is terms["Cabinet"]
    assert vocab.concepts[vocab.resolve("inside")] is terms["inside"]
    assert [r.dst for r in terms["inside"]._out["has_a"]] == [
        terms["PhysicalObject"],
        terms["Container"],
    ]


def test_observation_conflict():
    agent = cabinet(bindings={"allowed": ["x", "Container"]})
    with agent.episode(
        observation(allowed=False), scene={"objects": {"x": "Cabinet"}}
    ) as ep:
        verdict, _ = ep.transition(
            {"name": "insert", "params": {"destination": "cabinet"}},
            dict(ep.facts, opened=True),
            1,
            "dispatch",
        )
        assert not verdict.accepted and verdict.checks[-1]["status"] == "conflict"


def test_scene_polarity_and_profile_control():
    world = cabinet(
        bindings={"opened": ["chest", "Door"], "allowed": ["box", "contains", "pill"]},
        axioms={
            "closed": ["disjoint", "Cabinet", "Door"],
            "denied": ["negative", "box", "contains", "pill"],
        },
        profiles={"simulation": {"closed": False}},
        use=["simulation"],
    ).world
    scene = {"objects": {"chest": "Cabinet"}}
    assert world.bind(scene) == {"opened": None, "allowed": False}
    assert cabinet(
        bindings={"opened": ["chest", "Door"]},
        axioms={"closed": ["disjoint", "Cabinet", "Door"]},
    ).world.bind(scene) == {"opened": False}
    with pytest.raises(ValueError, match="whole scene"):
        cabinet(overrides={"containment@planning": False})
    with pytest.raises(ValueError, match="Unknown scene"):
        world.scene({"objects": {}, "relations": [["chest", "inside", "box"]]})


def test_service_parallel_clients_and_disconnect(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from urllib.error import URLError

    from domiknows.embodiedAgent.reasoning import local, reason

    monkeypatch.setenv("STUDIO_HOME", str(tmp_path))
    monkeypatch.delenv("RDFSHARP_ENDPOINT", raising=False)

    def run(kind):
        endpoint = local()
        return endpoint, reason([["type", "x", kind]], [["type", "x", "A"]])["answers"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(run, ["A", "B"])
    assert a[0] == b[0] and a[1] == [True] and b[1] == [False]
    monkeypatch.setenv("RDFSHARP_ENDPOINT", "http://127.0.0.1:1")
    monkeypatch.setenv("RDFSHARP_TOKEN", a[0]["token"])
    with pytest.raises(URLError):
        reason([])
    monkeypatch.setenv("RDFSHARP_ENDPOINT", a[0]["endpoint"])
    assert reason([])["status"] == "consistent"
