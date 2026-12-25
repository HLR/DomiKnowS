import pytest

from domiknows.embodiedAgent.instruments import reset_digest
from .igibson_capabilities import capabilities, slicer_tools


def test_slicer_requires_native_state_and_addressable_reset_body():
    scene = {"types": {"tool": "object"}}
    sample = dict(sensor="slicer", name="tool", bodies=[7], capability="Slicer")
    entry = {"records": [{"instances": ["tool"]}, sample]}
    assert slicer_tools(scene, entry, ["tool"]) == {"tool"}
    assert not slicer_tools(scene, entry, ["other"])
    assert not slicer_tools({"types": {}}, entry, ["tool"])
    for change in (dict(capability="Sliced"), dict(bodies=[]), dict(bodies=[True]),
                   dict(bodies=[7, 7]), dict(name="knife")):
        entry["records"][1] = dict(sample, **change)
        assert not slicer_tools(scene, entry, ["tool"])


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


def test_friction_hold_is_action_specific_and_rejects_assistance():
    from .igibson_capabilities import physical_grip
    from .audit import SceneEvidence
    from ..protocol import digest

    record = dict(action="left_grasp", subject="bag", initial_gap=.002,
                  prefix=[["open", "cabinet"]], dt=1/240,
                  wrist=[0., 0., 0.], rotation=[0., 0., 0., 1.],
                  motors=[[j, -1, .5, 1] for j in range(1, 11)],
                  ticks=[[i, [0, 0, min(i, 450)*.0001], [1, 8], [], [], False] for i in range(600)])
    entities = {"bag", "cabinet"}
    evidence = SceneEvidence({})
    source = "iGibson reset body assisted-grasp eligibility"
    evidence.action_affordances["left_grasp", "bag"] = ({"target_supports_action": False}, source)
    evidence.friction_grasps.add(physical_grip(record, entities))
    args = ("target_admits_action", 1, digest([["open", ["cabinet"]]]), "left_grasp", "bag", None)
    assert evidence.observe(*args)[0]["target_supports_action"]
    assert not evidence.observe(*args[:2], "wrong", *args[3:])[0]["target_supports_action"]
    assert not evidence.observe(args[0], 0, *args[2:])[0]["target_supports_action"]
    for column, value in [(0, 590), (1, [0, 0, .002]), (2, [1]), (3, [23]), (4, [-.001]), (5, True)]:
        tick = record["ticks"][-1]
        old, tick[column] = tick[column], value
        with pytest.raises(ValueError):
            physical_grip(record, entities)
        tick[column] = old


def test_mouth_requires_rigid_body_and_unobstructed_interior():
    import math
    from .igibson_capabilities import fixed_mouth
    offsets = [(0, 0)] + [(.006*math.cos(i*math.pi/4), .006*math.sin(i*math.pi/4)) for i in range(8)]
    reading = dict(bodies=[7], constraints=[], opening_joints=0, joints=[], box=[[-1]*3, [1]*3],
                   witness=dict(point=[0, 0, 0], down=[[7, [x, y, -.05], 1] for x, y in offsets],
                                side=[[7, .05] for _ in range(32)]))
    assert fixed_mouth(reading)
    assert not fixed_mouth(dict(reading, joints=[0]))
    assert not fixed_mouth(dict(reading, opening_joints=1))
    reading["witness"]["side"][2][0] = 8
    assert not fixed_mouth(reading)
