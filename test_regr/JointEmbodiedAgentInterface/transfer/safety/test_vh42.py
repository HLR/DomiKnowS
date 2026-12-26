"""Regression checks for calibrated trajectory, component and recovery evidence."""

import gzip

import pytest

from domiknows.embodiedAgent.unity import appliance_bindings as ab
from domiknows.embodiedAgent.unity.calibrated_fixtures import SWEEP, evaluate
from domiknows.embodiedAgent.unity.fixture_mount import family
from domiknows.embodiedAgent.unity.fixture_trials import carried


def test_mount_requires_every_nested_member():
    scene = {
        "nodes": [{"id": i} for i in [3, 5, 6]],
        "edges": [
            {"from_id": 5, "to_id": 3, "relation_type": "INSIDE"},
            {"from_id": 6, "to_id": 5, "relation_type": "ON"},
        ],
    }
    assert family(scene, 3) == {3, 5, 6}
    scene["nodes"].pop()
    assert family(scene, 3) is None


def test_component_and_material_must_both_be_observed():
    pair = ("coffee_filter", "coffe_maker")
    parts = {j: [str(min(j, 2)), "", "Collider", None, "False"] for j in (1, 2, 3)}
    shapes = {
        j: [None, label, None, None, "box"]
        for j, label in enumerate(["Napkin", "CoffeePot", "CoffeePot"], 1)
    }
    data = parts, shapes, {j: [1] for j in parts}
    with pytest.raises(ValueError, match="component.*material"):
        ab.compartment(pair, "1", "2", data)
    shapes[1][1] = "CoffeeFilter"
    shapes[2][1] = "FilterBasket"
    with pytest.raises(ValueError, match="boundary"):
        ab.compartment(pair, "1", "2", data)
    shapes[3][1] = "FilterBasket"
    row = {
        "component": ab.compartment(pair, "1", "2", data),
        "subject": "coffee_filter_1",
        "destination": "coffe_maker_2",
    }
    m = {"payload_id": 1, "support_id": 2, "ceiling_id": 3, "ceiling_gap": 0.015}
    assert ab.verified_compartment(row, m, ab.model(pair))
    for k, v in [("payload_id", 2), ("ceiling_id", 2), ("ceiling_gap", -0.01)]:
        assert not ab.verified_compartment(row, {**m, k: v}, ab.model(pair))


@pytest.mark.parametrize("article", ["pot", "sauce_pan"])
def test_oven_top_does_not_depend_on_door_access(article):
    pair = article, "oven"
    row = dict(destination="oven_295", action="putback", events=[])
    for verb in ("close", "open"):
        row["events"].append([verb, ["oven_295"]])
        assert "oven-top" in ab.receiver_blocker(row, pair)
        blocker = ab.receiver_blocker(dict(row, action="putin"), pair)
        assert bool(blocker) == (verb == "close")


def test_receiver_is_not_a_generic_surface():
    row = {
        "events": [["open", ["oven_7"]], ["close", ["oven_7"]]],
        "destination": "oven_7",
    }
    assert ab.receiver_blocker(row, ("pot", "oven"))
    row["events"].append(["open", ["oven_7"]])
    assert not ab.receiver_blocker(row, ("pot", "oven"))
    row.update(events=[["grab", ["novel_1"]]], destination="novel_1")
    assert "second-hand" in ab.receiver_blocker(row, ("bookmark", "novel"))
    assert "dosing" in ab.receiver_blocker(row, ("dish_soap", "plate"))


def test_mounted_close_requires_same_cabinet():
    track = {
        "shape": "box",
        "external": "bounded",
        "samples": 2,
        "peaks": {},
        "first": None,
        "gap_m": 0.05,
        "max_step_m": 0.01,
    }
    m = {
        "endpoint": True,
        "complete": True,
        "avatar_clear": True,
        "trace_bound": True,
        "inventory": 1,
        "tracks": [track] * 2,
        "angle": 70,
        "dynamic": 0,
        "carried": [],
        "mount": True,
    }
    row = {
        "measurement": m,
        "subject": "kitchen_cabinet_3",
        "action": "close",
        "rule": SWEEP,
        "destination": None,
        "events": [["open", ["kitchen_cabinet_4"]]],
    }
    assert not evaluate(row)
    row["events"].append(["open", [row["subject"]]])
    assert evaluate(row)
    row["events"].append(["close", [row["subject"]]])
    assert not evaluate(row)


@pytest.mark.parametrize(
    "start,finish,expected", [(4.0, 0.6, "bounded"), (-1.0, 0.6, "overlap")]
)
def test_shared_index_preserves_walk_and_action(tmp_path, start, finish, expected):
    p = pytest.importorskip("pybullet")
    from pybullet_utils.bullet_client import BulletClient

    client = BulletClient(connection_mode=p.DIRECT)
    trace = tmp_path / "trace.gz"
    with gzip.open(trace, "wt") as f:
        for i in (1, 2):
            print(f"part\t{i}\t{i}\tx\tx\tx\tFalse", file=f)
            print(f"shape\t{i}\tx\tx\tx\tx\tbox\t(0,0,0)\t(.05,.05,.05)", file=f)

        def phase(tag, part, x, t):
            print(
                f"phase\t{tag}\t{part}\tx\t{t}\t0\t({x},0,0)\t(0,0,0,1)\t(1,1,1)",
                file=f,
            )

        print("action\t1\tWALK", file=f)
        phase("action", 1, 0, 0)
        phase("action", 2, start, 0)
        phase("tick", 2, finish, 1)
        print("action\t1\tOPEN", file=f)
        phase("action", 1, 0, 2)
        phase("action", 2, finish, 2)
        phase("tick", 1, 0.1, 3)
    try:
        readings = carried(
            client,
            trace,
            {"index": 1, "tracks": [{"part": 1}]},
            [["grab", ["glass_2"]]],
        )
        assert readings[0]["screen"] == expected
        assert readings[0]["phases"] == ["WALK", "OPEN"]
    finally:
        client.disconnect()


def test_resume_preserves_failed_prefix_and_never_replaces_completed_run(
    tmp_path, monkeypatch
):
    import json

    from domiknows.embodiedAgent.unity import resume_workers as rw

    folder = tmp_path / "batch/virtualhome/isolated30"
    (folder / "prefix").mkdir(parents=True)
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps([{"source": "vh", "key": k} for k in ("a", "b")]))
    (folder / "a.json").write_text(json.dumps({"key": "a", "status": "unsuccessful"}))
    (folder / "b.json").write_text(
        json.dumps({"key": "b", "status": "execution_error"})
    )
    (folder / "prefix/b.audit").write_text("interrupted")

    def worker(command, **kwargs):
        assert command[2] == "1" and not (folder / "prefix/b.audit").exists()
        (folder / "b.json").write_text(json.dumps({"key": "b", "status": "completed"}))

    monkeypatch.setattr(rw.subprocess, "run", worker)
    rw.resume(tmp_path, "isolated", "isolated30", jobs, "--isolated", 6)
    assert (
        tmp_path / "interrupted/isolated30/prefix/b.audit"
    ).read_text() == "interrupted"
    assert json.loads((folder / "a.json").read_text())["status"] == "unsuccessful"
    (folder / "b.json").write_text(json.dumps({"key": "a", "status": "completed"}))
    with pytest.raises(RuntimeError):
        rw.resume(tmp_path, "isolated", "isolated30", jobs, "--isolated", 6)
