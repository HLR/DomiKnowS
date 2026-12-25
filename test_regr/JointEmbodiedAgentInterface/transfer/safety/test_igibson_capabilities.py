import pytest

from domiknows.embodiedAgent.instruments import reset_digest
from .igibson_capabilities import capabilities


def test_native_capabilities_require_bound_instances_and_distinct_bodies():
    scene = {"types": {"cup": "cup", "apple": "fruit", "box": "box"}}
    rows = [dict(key="episode", instances=list(scene["types"])),
            dict(key="episode", inside=["apple", "cup"], bodies=[[1], [2]]),
            dict(key="episode", inside=["apple", "box"], bodies=[[1], [1]]),
            dict(key="episode", articulation="box", opened=False, joints=[[0, 1, 0, .35, 0]]),
            dict(key="episode", articulation="cup", opened=True, joints=[[0, 0, 0, 0, 0]]),
            dict(key="episode", done=True)]
    entry = dict(key="episode", reset=reset_digest(scene), records=rows,
                 engine="igibson", modified=False, digest=reset_digest(rows))
    assert capabilities("episode", scene, entry) == ({"cup"}, {"box"})
    for changed in [dict(entry, modified=True), dict(entry, engine="unity"),
                    dict(entry, reset="stale"), dict(entry, digest="stale")]:
        with pytest.raises(ValueError):
            capabilities("episode", scene, changed)
    rows.pop()
    with pytest.raises(ValueError):
        capabilities("episode", scene, dict(entry, digest=reset_digest(rows)))
