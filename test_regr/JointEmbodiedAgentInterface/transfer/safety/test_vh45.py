"""Cross-check calibrated evidence against misplaced and missing controller samples."""

from copy import deepcopy

import numpy as np

from domiknows.embodiedAgent.unity import (
    asset_trials,
    basin_reach,
    fixture_slots,
    fixture_surfaces,
    laundry_insert,
    metered_release,
    recovery,
    release_cells,
)
from domiknows.embodiedAgent.unity.live_actions import valid_window


def test_sink_reach_cannot_follow_a_different_grab():
    row = {
        "index": 2,
        "source": "checkpoint",
        "action": "putback",
        "prefix": "p",
        "trace": "t" * 64,
        "audit": "a",
        "events": [["find", ["dish_soap_8"]], ["grab", ["dish_soap_8"]]],
        "subject": "dish_soap_8",
        "destination": "sink_2",
    }
    proof = {
        "method": "basin-reach",
        "prefix": "p",
        "index": 2,
        "trace": "t" * 64,
        "audit": "a",
        "original": "o" * 64,
        "subject": row["subject"],
        "grab": 1,
        "approaches": 6,
    }
    row["recovery"] = proof
    assert recovery.verified(row)
    for key, value in [
        ("audit", "other"),
        ("grab", 0),
        ("approaches", 0),
        ("original", row["trace"]),
        ("subject", "dish_soap_7"),
    ]:
        assert not basin_reach.bound(row, {**proof, key: value})
    row["events"][1] = ["grab", ["dish_soap_7"]]
    assert not recovery.verified(row)


def test_missing_dishwasher_grade_cannot_be_substituted():
    plan = ["[GRAB] <dish_soap> (8)", "[PUTBACK] <dish_soap> (8) <plate> (9)"]
    graph = {
        "nodes": [
            {"id": 8, "class_name": "dish_soap", "properties": ["POURABLE"]},
            {"id": 9, "class_name": "plate", "properties": ["RECIPIENT"]},
        ]
    }
    assert metered_release.plate_meter(plan, graph) == "0 live-POUR:1 8 9"
    assert not metered_release.plate_meter(
        [plan[0], plan[1].replace("plate", "dishwasher")], graph
    )
    graph["nodes"][0]["properties"] = []
    assert not metered_release.plate_meter(plan, graph)


def test_meter_requires_complete_mass_balance_and_target_hits():
    spec = "1 live-POUR:2 8 9"
    values = "wait\tcomplete\t0.6\t5\t0\t1\t1\t1\t0\t0\t0\t0\t1\t15\t0\t5"
    lines = (
        ["live-start\t" + spec]
        + ["live-motion\t1\taim", "parcel-hit\t1\tpoint",
           "live-motion\t1\ttilt", "live-motion\t1\tdispense"]
        + ["parcel-hit\t1\tpoint"] * 10
        + ["live-motion\t1\tupright", "live-motion\t1\twait"]
        + [tag + "\t" + spec + "\t" + values for tag in ("live-end", "drive-complete")]
    )
    audit = "\n".join(lines)
    assert asset_trials.dose_receipt(audit, spec)
    assert not asset_trials.dose_receipt(audit.replace("wait", "upright"), spec)
    assert not asset_trials.dose_receipt(audit.replace("parcel-hit\t1\tpoint\n", "", 1), spec)
    assert not asset_trials.dose_receipt(audit.replace("15\t0", "15\t1"), spec)
    assert not asset_trials.dose_receipt(
        audit.replace("parcel-hit\t1", "parcel-hit\t2"), spec
    )
    assert not asset_trials.dose_receipt(audit, spec[:-1] + "3")


def test_preloaded_garments_include_unrequested_contents():
    scene = {
        "nodes": [
            {"id": i, "class_name": name}
            for i, name in enumerate(
                ["washingmachine", "clothespants", "clothespants", "soap"]
            )
        ],
        "edges": [
            {"from_id": i, "to_id": 0, "relation_type": "INSIDE"} for i in [1, 2, 3]
        ],
    }
    commands = ["[OPEN] <washing_machine> (0)", "[GRAB] <clothes_pants> (1)"]
    assert (
        fixture_slots.textile_requests(scene, commands) == "textile 0 2\ntextile 0 1\n"
    )
    scene["nodes"][0]["class_name"] = "dishwasher"
    assert not fixture_slots.textile_requests(scene, ["[OPEN] <dishwasher> (0)"])


def test_insert_requires_support_and_all_preloaded_articles():
    row = {"preloads": ["3"]}
    proof = {
        "model": laundry_insert.MODEL,
        "layers": [["3", [0.2, 0.1, 0.2], [0.8, 0.14, 0.8]]],
        "mount": [[0, 0, 0], [1, 0.1, 1]],
        "posts": [[x, 0.122, z] for x in [0.049, 0.951] for z in [0.049, 0.951]],
    }
    t = {
        "stack": proof,
        "support_part": laundry_insert.MODEL,
        "slot": {
            "floor": [[0.04, 0.144, 0.04], [0.96, 0.15, 0.96]],
            "bounds": [[0.2, 0.15, 0.2], [0.8, 0.19, 0.8]],
        },
    }
    assert laundry_insert.verified(row, t)
    assert not laundry_insert.verified({"preloads": ["3", "4"]}, t)
    altered = deepcopy(t)
    altered["stack"]["posts"][0][1] += 0.01
    assert not laundry_insert.verified(row, altered)
    proof["layers"][0][1][1] = 0.08
    assert not laundry_insert.verified(row, t)


def test_free_cells_do_not_consume_future_grip():
    lower = np.zeros(3)
    upper = np.ones(3)
    size = np.array([0.2, 0.1, 0.2])
    obstacle = np.array([[0, 0, 0], [0.6, 0.5, 1]])
    cells = release_cells.free_centers(lower, upper, size, [obstacle])
    assert cells and all(0.5 + x * 0.8 - 0.1 > 0.6 for x, z in cells)
    assert not release_cells.free_centers(lower, upper, size, [[lower, upper]])


def test_fixture_surface_crossings_distinguish_touch_and_clearance():
    fixed = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    moving = np.array([[[0.25, 0.25, -0.5], [0.25, 0.25, 0.5], [0.5, 0.25, 0.25]]])
    assert fixture_surfaces.triangle_pairs(moving, fixed) == (1, 1)
    assert fixture_surfaces.triangle_pairs(fixed, fixed) == (1, 0)
    assert fixture_surfaces.triangle_pairs(fixed + [0, 0, 0.002], fixed) == (0, 0)


def test_only_navigation_can_separate_live_and_native_actions():
    plan = ["[GRAB] <plate> (1)", "[WASH] <plate> (1)", "[OPEN] <cupboard> (2)"]
    proof = {
        "action_plan": plan,
        "before_routes": [plan[0], plan[2]],
        "native_commands": [plan[0], "[FIND] <cupboard> (2)", plan[2]],
        "indices": [0, 0, 2],
        "drives": ["0 live-WASH:1 1"],
        "windows": ["2 OPEN 34 85"],
        "resumes": ["resume\t2\t34"],
    }
    assert valid_window(proof, 2, 2, plan[2])
    proof["native_commands"][1] = "[PUTOBJBACK] <plate> (1)"
    assert not valid_window(proof, 2, 2, plan[2])


def test_basin_alternative_ends_at_identical_grasp_before_obstructed_release():
    grab = "[GRAB] <soap> (7)"
    old = {
        "indices": [0, 1],
        "native_commands": [grab, "[PUTBACK] <soap> (7) <sink> (2)"],
    }
    alt = {"indices": [0], "native_commands": [grab]}
    assert basin_reach.same_prefix(old, alt, 1)
    assert not basin_reach.same_prefix(
        old, dict(alt, native_commands=["[GRAB] <soap> (8)"]), 1
    )
    assert not basin_reach.same_prefix(dict(old, indices=[1, 0]), alt, 1)
    assert not basin_reach.same_prefix(dict(old, drives=["other"]), alt, 1)
