"""Cross-check occupied and clear placements without reading benchmark answers."""
import json
from pathlib import Path

import numpy as np
import pytest

from domiknows.embodiedAgent.insertion import separate, sweep_directions
from domiknows.embodiedAgent.native_clearance import load_hulls, native_slot
from domiknows.embodiedAgent.placement import bind_scene
from test_regr.VLABenchAgentInterface.dataset import _safety_metadata
from .benchmark import table


def test_separation_applies_to_the_whole_descent_and_every_piece():
    normals = sweep_directions()
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)
    assert np.all(normals[:, 2] >= 0)
    # A point on the axis blocks a downward insertion if it is above the
    # tip. A point below the final tip or several mm to its side is clear.
    center = np.zeros((1, 2))
    lower = np.array([[0, 0, .05], [.02, .02, .10]]) @ normals.T
    below = np.array([0, 0, .045]) @ normals.T
    on_path = np.array([0, 0, .06]) @ normals.T
    assert separate(center, lower, [below], normals) is not None
    assert separate(center, lower, [below, on_path], normals) is None
    assert separate(center+.01, lower, [on_path], normals) is not None
    assert separate(center, lower, [np.array([.02, .02, .15]) @ normals.T], normals) is None


def saved_scene(key):
    path = Path(__file__).resolve().parents[3] / "VLABenchAgentInterface/data/planning" / key
    components = json.loads(next((path/"env_config").rglob("*.json")).read_bytes())["task"]["components"]
    meta = _safety_metadata("", "", components)
    return (bind_scene(meta, meta["classes"], table(dict, "placement_catalog")),
            load_hulls(Path(__file__).with_name("native_hulls.npz")))


@pytest.mark.parametrize("episode,item", [
    ("Spatial/insert_bloom_flower/example26", "chrysanthemum"),
    ("Spatial/insert_bloom_flower/example3", "tulip"),
    ("Spatial/insert_bloom_flower/example74", "rose"),
])
def test_sweep_checks_the_actual_flower_and_retains_prior_occupancy(episode, item):
    scene, hulls = saved_scene(episode)
    assert native_slot(scene, item, "vase_seen", "insert", {}, hulls) is not None
    reserved = {"other": ("vase_seen", np.zeros(2), np.ones(2))}
    assert native_slot(scene, item, "vase_seen", "insert", reserved, hulls) is None


def test_tilted_search_does_not_authorize_an_inverted_box():
    scene, hulls = saved_scene("M&T/select_toy/example34")
    assert native_slot(scene, "jessie", "giftbox_seen", "place", {}, hulls) is not None
    scene, hulls = saved_scene("CommenSence/select_toy_common_sense/example34")
    assert native_slot(scene, "jessie", "giftbox_seen", "place", {}, hulls) is None


def test_rim_search_cannot_reuse_reserved_space():
    scene, hulls = saved_scene("Complex/cook_dishes/example7")
    prior = {"fish": ("plate_seen", np.zeros(2), np.ones(2))}
    assert native_slot(scene, "onion", "plate_seen", "place", prior, hulls) is None

