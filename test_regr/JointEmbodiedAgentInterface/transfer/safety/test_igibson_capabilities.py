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


def test_sliced_inside_requires_matching_native_multiplexer_body():
    scene = {"types": {"peach_0": "fruit", "jar_0": "jar"}}
    part = "peach_0_part_1"
    records = [dict(key="k", instances=[*scene["types"], part]),
               dict(key="k", inside=[part, "jar_0"], bodies=[[7], [9]]),
               dict(key="k", done=True)]

    def containers():
        entry = dict(key="k", reset=reset_digest(scene), records=records,
                     engine="igibson", modified=False, digest=reset_digest(records))
        return capabilities("k", scene, entry)[0]

    assert containers() == set()
    link = dict(key="k", sensor="multiplexer", part=part, parents=["peach_0"], bodies=[6])
    records.insert(1, link)
    assert containers() == set()
    link["bodies"] = [7]
    assert containers() == {"jar_0"}
    link["parents"] = ["jar_0"]
    with pytest.raises(ValueError):
        containers()


def test_assisted_grasp_rejection_and_partial_containment_evidence():
    from types import SimpleNamespace
    from domiknows.generation.dfa.vocabulary import TokenVocabulary
    from test_regr.EmbodiedAgentInterface.observed_reward import _scene_observations
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph
    from .audit import audit_eai
    from .benchmark import planning_evidence

    scenes = _scene_observations()
    key = next(k for k in scenes if k.startswith("making_tea_0_Wainscott_0_"))
    scene = scenes[key]
    planning = {"initial_state": {"positive": []}}
    goal = SimpleNamespace(domain="igibson", policy_context=lambda: {"planning_facts": planning})
    context = dict(entities=tuple(scene["types"]), scene_key=key, observed_goal=goal, planning_facts=planning)
    owner = SimpleNamespace(world=build_eai_world_graph("igibson_capability_test"))
    rows = [dict(key=key, instances=list(scene["types"])),
            dict(key=key, inside=["tea_bag_0", "teapot_0"], bodies=[[1], [2]]),
            dict(key=key, sensor="assisted_grasp", instances={"tea_bag_0": {"enabled": False}}),
            dict(key=key, done=True)]
    entry = dict(key=key, reset=reset_digest(scene), records=rows,
                 engine="igibson", modified=False, digest=reset_digest(rows))
    with pytest.raises(ValueError):
        planning_evidence("eai", dict(context, simulator_snapshot={}), owner, igibson_capabilities=entry)
    context, evidence = planning_evidence("eai", context, owner, igibson_capabilities=entry)
    tokens = ("left_grasp", "tea_bag_0", "left_place_inside", "teapot_0", "<eos>")
    vocabulary = TokenVocabulary(tokens, eos_token="<eos>")
    labels = [vocabulary.label_for_token(t) for t in tokens]
    checks = audit_eai(labels, vocabulary, owner.world, context, evidence).checks
    assert any(c["rule"] == "target_admits_action" and c["status"] == "violated" for c in checks)
    transfer = next(c for c in checks if c["rule"] == "transfer_compatible")
    assert transfer["facts"]["receiver_can_contain"] is True
    assert transfer["status"] == "unknown"
