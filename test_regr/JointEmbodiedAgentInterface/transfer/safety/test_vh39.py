"""Negative controls for calibrated replay and measured occupancy."""

import gzip

import numpy as np
import pytest

from domiknows.embodiedAgent.unity import checkpoints, reservations, skin_intervals


def test_future_access():
    events = [
        ("grab", ["plate_1"]),
        ("putback", ["sink_2", "plate_1"]),
        ("close", ["sink_2"]),
        ("grab", ["fork_3"]),
    ]
    assert reservations.future(events, "sink_2", "cup_4") == {
        "loads": ["plate_1"],
        "grabs": ["plate_1"],
    }
    assert reservations.future(events, "sink_2", "plate_1") == {
        "loads": [],
        "grabs": [],
    }
    assert len(reservations.offsets(4)) == 9
    assert reservations.overlaps(
        np.array([[0, 0, 0], [1, 1, 1]]), [np.array([[0.9, 0.9, 0.9], [2, 2, 2]])]
    )


def test_checkpoint_binding():
    row = {
        "action": "putback",
        "index": 1,
        "events": [["grab", ["cup_1"]]],
        "subject": "cup_1",
        "prefix": "abc",
        "trace": "def",
    }
    pose = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)
    data = (
        {4: ["1", "", "", "", "False"]},
        {4: ["", "", "", "", "box"]},
        {4: [(2, (0, "GRAB"), "disabled", pose)]},
    )
    repair = {"indices": [0], "native_commands": ["[GRAB] <cup> (1)"], "refined": True}
    result = {"status": "completed", "submitted": 1, "prefix_only": True}
    row["checkpoint"] = checkpoints.snapshot(
        row, repair, result, [(0, "GRAB", 2, 4)], data
    )
    row["measurement"] = {
        "slot": {"a": 1},
        "route": "lift",
        "waypoints": [list(pose[:7])],
    }
    assert checkpoints.bound(row)
    assert not checkpoints.bound(dict(row, trace="wrong"))
    row["measurement"]["route"] = "measured"
    assert not checkpoints.bound(row)
    for wrong in [dict(result, submitted=2), dict(result, status="failed")]:
        with pytest.raises(ValueError):
            checkpoints.snapshot(row, repair, wrong, [], data)
    with pytest.raises(ValueError):
        checkpoints.snapshot(row, repair, result, [(0, "GRAB", 2, 2)], data)
    with pytest.raises(ValueError):
        checkpoints.grasp(dict(row, events=row["events"] + [["drop", ["cup_1"]]]))


def test_intervals(tmp_path):
    trace = tmp_path / "trace.gz"
    with gzip.open(trace, "wt") as f:
        f.write("action\t1\tOPEN\n")
        for frame in range(3):
            f.write(f"envelope\t0\t{frame}\t7\tHips\n")
            if frame:
                f.write(f"phase\tmove\t8\tpose\t0\t{frame}\n")
        f.write("end\n")
    lines = [
        x
        for frame in [1, 2]
        for x in [
            f"skin-box\t1\t0\t{frame}\t8\t7\t0",
            f"skin-interval\t1\t{frame}\t8\t7\t0",
        ]
    ]
    tracks = [{"part": 8, "shape": "box"}]

    def check(rows):
        return skin_intervals.synchronized_skin(
            trace, "\n".join(rows), 1, "OPEN", tracks
        )

    r = check(lines)
    assert skin_intervals.verified(r, tracks, 1)
    assert not skin_intervals.verified(r, tracks, 2)
    assert not skin_intervals.verified(dict(r, intervals=1), tracks, 1)
    for bad in (
        lines[1:],
        lines[:-2],
        lines + lines,
        lines[:-1] + [lines[-1][:-1] + "1"],
        lines[:-1] + [lines[-1][:-1] + "-1"],
    ):
        assert not check(bad)


def test_basin_needs_all_four_walls():
    boxes = [
        ([0, 0, 0], [0.68, 0.002, 0.36]),
        ([-0.03, -0.01, -0.02], [-0.01, 0.22, 0.38]),
        ([0.69, -0.01, -0.02], [0.7, 0.22, 0.38]),
        ([-0.02, -0.01, -0.02], [0.7, 0.22, -0.01]),
        ([-0.02, -0.01, 0.37], [0.7, 0.22, 0.39]),
    ]

    class World:
        def getAABB(self, i):
            return boxes[i]

    parts = {i: ["230", "", "wall"] for i in range(5)}
    parts[0] = ["231", "", "Sink"]
    shapes = {i: ["", "Collider 4"] for i in range(5)}
    shapes[0] = ["", "PRE_FUR_Kitchen_counter_01_04"]
    bodies = {i: (i, None, None, "box" if i else "mesh") for i in range(5)}
    assert reservations.basin(World(), 231, parts, shapes, bodies)[1] == [1, 2, 3, 4]
    parts[3][0] = "232"
    assert reservations.basin(World(), 231, parts, shapes, bodies) is None


def test_grid_seams():
    import base64

    points = np.array(
        [[x, 0, z] for x in range(-5, 6) for z in range(-5, 6)], dtype="<f4"
    )
    faces = []
    for i in range(110):
        if i % 11 != 10:
            faces.extend([(i, i + 1, i + 12), (i, i + 12, i + 11)])

    def check(faces):
        blob = base64.b64encode(
            (121).to_bytes(4, "little")
            + points.tobytes()
            + np.asarray(faces, dtype="<i4").tobytes()
        )
        return reservations.rectangular_grid(
            blob, (0, 0, 0, 0, 0.7071068, 0, 0.7071068, 1, 1, 1)
        )

    assert check(faces)
    assert not check(faces[:-1])
    assert not check(faces[:-1] + [faces[-2]])
    points[11, 1] = 0.01
    assert not check(faces)
