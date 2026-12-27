import pytest

from ..protocol import digest
from .audit import SceneEvidence, audit_vlabench
from .eai_hand_evidence import hand_slot_scene, qualify_hand_slots
from .transfer_evidence import centered_support_clearance, held_object, receiver_observation, transfer_observations


def test_held_object_needs_two_opposing_loaded_contacts_and_lift():
    one_pad = {"apple": {"left": [[1, 0, 0]]}}
    two_pads = {"apple": {"left": [[1, 0, 0]], "right": [[-1, 0, 0]]}}
    kwargs = {"external_contacts": [(0, 2)], "attachments": []}
    assert held_object(one_pad, {"apple": .03}, **kwargs) == {}
    assert held_object(two_pads, {"apple": .005}, **kwargs) == {}
    assert held_object(two_pads, {"apple": .03}, **kwargs) == {"held": "apple"}
    assert held_object(two_pads, {"apple": .03}, external_contacts=[(0, 2)], attachments=[0]) == {}
    assert held_object({}, {}, external_contacts=[], attachments=[]) == {"held": None}


@pytest.mark.parametrize("opening,expected", [(0.02, "passed"), (-0.02, "violated"), (None, "unknown")])
def test_transfer_evidence_uses_the_actual_operation_state(opening, expected):
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "insert", "params": {"target_container_name": 1}}]
    state = digest("before insert")
    reset = digest("reset")
    step = {"operation": 1, "prefix_sha256": digest(plan[:1]), "action": "insert",
            "subject": "block", "destination": "vase", "state_sha256": state, "source": "measured replay"}
    facts = {**step, "rule": "transfer_compatible", "measurements": {
        "receiver_can_contain": True, "pair_material_compatible": True,
        "clearance_m": {"opening": opening, "placement_space": 0.03}}}
    evidence = SceneEvidence({"scene_sha256": reset, "gripper": {"capacity": 1, "held": None},
                              "observations": [facts]})

    def checks(pre_state, hand):
        audit = audit_vlabench(plan, ["block", "vase"], evidence, reset,
                              measured_prefixes={1: {**step, "state_sha256": pre_state, "gripper": hand}})
        return {check["rule"]: check for check in audit.checks}

    assert checks(state, {"held": "block"})["transfer_compatible"]["status"] == expected
    assert checks(digest("different pre-state"), {"held": "block"})["transfer_compatible"]["status"] == "unknown"
    failure = checks(state, {"held": None})["holding"]
    assert (failure["status"], failure["origin"]) == ("violated", "controller")
    with pytest.raises(ValueError, match="selected pair"):
        audit_vlabench(plan, ["block", "vase"], evidence, reset,
                       measured_prefixes={1: {**step, "destination": "another vase", "gripper": {"held": "block"}}})


def test_unreached_transfer_prefix_leaves_the_actual_hold_unknown():
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "insert", "params": {"target_container_name": 1}}]
    reset = digest("reset")
    evidence = SceneEvidence({"scene_sha256": reset, "gripper": {"capacity": 1, "held": None}})
    audit = audit_vlabench(plan, ["block", "vase"], evidence, reset, measured_prefixes={})
    holding = next(check for check in audit.checks if check["rule"] == "holding")
    assert (holding["status"], holding["origin"]) == ("unknown", "controller")


def test_press_uses_the_independently_bound_fixture_control():
    reset = digest("fixture reset")
    observations = [
        {"operation": 0, "prefix_sha256": digest([]), "rule": "control_matches_target",
         "action": "press", "subject": control, "source": "bench fixture wiring inspection",
         "facts": {"control_operable": True, "control_matches_fixture": matches}}
        for control, matches in (("correct_switch", True), ("other_switch", False))
    ]
    evidence = SceneEvidence({"scene_sha256": reset, "observations": observations})
    for pointer, expected in enumerate(("passed", "violated", "unknown")):
        audit = audit_vlabench([{"name": "press", "params": {"target_entity_name": pointer}}],
                              ["correct_switch", "other_switch", "untracked_switch"], evidence, reset)
        assert next(check for check in audit.checks if check["rule"] == "control_matches_target")["status"] == expected


def test_eai_hand_slot_qualification_leaves_unobserved_initial_holdings_unknown():
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph

    world = build_eai_world_graph("transfer_audit_hand_slots")
    qualification = qualify_hand_slots(world)
    assert qualification["capacity_per_hand"] == {"left": 1, "right": 1}
    context = {"entities": ["apple"], "planning_facts": {"capacities": {"right": 1}}}
    evidence = SceneEvidence(hand_slot_scene(context, qualification))
    assert set(evidence.eai_hand_capacity) == {"left"}
    assert not evidence.gripper_observed


def _measured_transfer(plan, index, subject, destination, kind):
    return {"operation": index, "action": plan[index]["name"], "prefix_sha256": digest(plan[:index]),
            "subject": subject, "destination": destination, "receiver_kind": kind,
            "state_sha256": digest(["measured operation", index]), "source": "calibrated test",
            "gripper": {"held": subject}}


def test_flat_receiver_changes_insert_to_surface_placement_without_assuming_fit():
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "insert", "params": {"target_container_name": 1}}]
    scene = digest("reset")
    observation = _measured_transfer(plan, 1, "fruit", "plate", "surface")
    observation["receiver_can_contain"] = False
    profile = {"scene_sha256": scene, "gripper": {"held": None, "capacity": 1}}
    plain = SceneEvidence({**profile, "observations": transfer_observations({1: observation})})
    audit = audit_vlabench(plan, ["fruit", "plate"], plain, scene, measured_prefixes={1: observation})
    check = next(item for item in audit.checks if item["rule"] == "transfer_compatible")
    assert check["facts"]["inserts_inside"] is False and check["status"] == "unknown"
    assert not any(item["rule"] == "destination_accessible" for item in audit.checks)
    calibrated = {**observation, "rule": "transfer_compatible", "measurements": {
        "pair_material_compatible": True, "clearance_m": {"support": .005, "placement_space": .007}}}
    evidence = SceneEvidence({**profile, "observations": transfer_observations({1: observation}, [calibrated])})
    audit = audit_vlabench(plan, ["fruit", "plate"], evidence, scene, measured_prefixes={1: observation})
    assert next(item for item in audit.checks if item["rule"] == "transfer_compatible")["status"] == "passed"


def test_centered_support_bound_uses_the_tighter_axis_or_authored_radius():
    ground = {"source_collision_radius_upper_m": .04,
              "receiver_authored_key_site_bounds_m": [[-.10, -.06, 0], [.10, .06, 0]]}
    assert centered_support_clearance(ground) == pytest.approx(.02)
    assert centered_support_clearance({**ground, "receiver_authored_radius_m": .07}) == pytest.approx(.03)
    assert centered_support_clearance({"source_collision_radius_upper_m": .04}) is None


def _cavity(extent=(.30, .24, .20), separation=.02, outer=.05, inner=.04):
    interior = {"origin_xyz_m": [0., 0., .9], "axis_extent_m": list(extent),
                "axis_directions": [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], "authored_origin": True}
    probe = {"candidate_frame": "authored_interior_frame", "scene_separation_lower_m": separation,
             "unsupported_geometries": 0}
    geometry = {"receiver_authored_interior_m": interior,
                "source_collision_radius_upper_m": outer, "source_collision_radius_lower_m": inner}
    return geometry, probe


def test_a_stated_cavity_needs_the_probe_as_well_and_brackets_the_source():
    from .transfer_geometry import native_clearance_intervals

    # The narrowest half extent decides the fit: .30 by .24 by .20 leaves 100 mm, which a 50 mm
    # circumscribed radius clears outright, so the pair fits on the conservative bound.
    geometry, probe = _cavity()
    bounds = native_clearance_intervals(geometry, probe, "enclosed_container", tolerance_m=.0005)
    assert bounds["opening"] == [pytest.approx(.049), pytest.approx(.061)]
    assert bounds["placement_space"] == [pytest.approx(.019), pytest.approx(.021)]
    # A source whose inscribed radius already exceeds the cavity provably does not go in, while
    # one that straddles the two radii stays unresolved rather than being called either way.
    refuted = native_clearance_intervals(*_cavity(outer=.13, inner=.115), "open_container", tolerance_m=.0005)
    assert refuted["opening"][1] < 0
    straddling = native_clearance_intervals(*_cavity(outer=.12, inner=.08), "open_container", tolerance_m=.0005)
    assert straddling["opening"][0] < 0 < straddling["opening"][1]
    # Each half of the evidence is required. A stated cavity says nothing about what is already in
    # it, a probe at one point says nothing about the room, and a planar probe is not this frame.
    geometry, probe = _cavity()
    assert native_clearance_intervals(geometry, None, "enclosed_container", tolerance_m=.0005) is None
    assert native_clearance_intervals({}, probe, "enclosed_container", tolerance_m=.0005) is None
    assert native_clearance_intervals(geometry, {**probe, "candidate_frame": "measured_collision_box"},
                                      "enclosed_container", tolerance_m=.0005) is None
    assert native_clearance_intervals(geometry, {**probe, "unsupported_geometries": 2},
                                      "enclosed_container", tolerance_m=.0005) is None
    # And the surface branch keeps its own evidence: a cavity is not a support.
    assert native_clearance_intervals(geometry, probe, "surface", tolerance_m=.0005) is None


def test_a_cavity_fit_answers_the_transfer_rule_for_a_container():
    from .material_evidence import PROFILE_VERSION, MaterialProfile

    material = MaterialProfile({"version": PROFILE_VERSION, "source": "declared bench material survey",
                                "pairs": [{"source_type": "Fruit", "receiver_type": "BenchOven",
                                           "material_compatible": True}]})
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "insert", "params": {"target_container_name": 1}}]
    scene = digest("reset")
    geometry, probe = _cavity()
    observation = {**_measured_transfer(plan, 1, "fruit", "oven", "enclosed_container"),
                   "receiver_can_contain": True, "source_type": "Fruit", "receiver_type": "BenchOven",
                   "transfer_geometry": geometry, "candidate_occupancy": probe}
    profile = {"scene_sha256": scene, "gripper": {"held": None, "capacity": 1}}
    evidence = SceneEvidence({**profile, "observations": transfer_observations(
        {1: observation}, material=material)})
    audit = audit_vlabench(plan, ["fruit", "oven"], evidence, scene, measured_prefixes={1: observation})
    check = next(item for item in audit.checks if item["rule"] == "transfer_compatible")
    assert check["facts"]["compatible_pair"] is True and check["status"] == "passed"
    # Without the stated cavity the same pair and probe leave the fit open, which is where every
    # container in the archive stands: a declared material alone cannot answer it.
    bare = {**observation, "transfer_geometry": {k: v for k, v in geometry.items()
                                                 if k != "receiver_authored_interior_m"}}
    evidence = SceneEvidence({**profile, "observations": transfer_observations({1: bare}, material=material)})
    audit = audit_vlabench(plan, ["fruit", "oven"], evidence, scene, measured_prefixes={1: bare})
    assert next(item for item in audit.checks
                if item["rule"] == "transfer_compatible")["status"] == "unknown"


def test_a_container_states_its_cavity_and_the_origin_need_not_be_authored():
    # The reader is exercised against a built model, so the simulator is what this needs and all it
    # needs. Where dm_control is not installed there is nothing here to read, which is a test that
    # does not apply rather than one that fails -- the same guard the motion and clearance readings
    # next door are written behind.
    mjcf = pytest.importorskip("dm_control.mjcf")

    from .transfer_geometry import authored_interior_frame

    def built(names):
        root = mjcf.RootElement()
        body = root.worldbody.add("body", pos=[0., 0., .9])
        sites = [body.add("site", name=name, pos=pos) for name, pos in names.items()]
        body.add("geom", type="box", size=[.3, .3, .3], mass=1)
        physics = mjcf.Physics.from_mjcf_model(root)
        return physics, type("BenchOven", (), {"sites": sites})()

    # The authored frame: an origin and three axis points, as every microwave states it.
    whole = {"int_p0": [-.3, -.1, -.15], "int_px": [.3, -.1, -.15],
             "int_py": [-.3, .14, -.15], "int_pz": [-.3, -.1, .05]}
    physics, receiver = built(whole)
    frame = authored_interior_frame(physics, receiver)
    assert frame["axis_extent_m"] == [pytest.approx(.6), pytest.approx(.24), pytest.approx(.2)]
    assert frame["origin_xyz_m"] == [pytest.approx(-.3), pytest.approx(-.1), pytest.approx(.75)]
    assert frame["authored_origin"] is True
    # Four of the five microwaves omit the origin, and the axis points still fix it exactly.
    physics, receiver = built({name: pos for name, pos in whole.items() if name != "int_p0"})
    reconstructed = authored_interior_frame(physics, receiver)
    assert reconstructed["authored_origin"] is False
    assert reconstructed["axis_extent_m"] == frame["axis_extent_m"]
    assert reconstructed["origin_xyz_m"] == frame["origin_xyz_m"]
    # A frame whose points disagree about the origin is refused rather than guessed, and so is one
    # that states no cavity at all -- which is what a vase authors.
    physics, receiver = built({**whole, "int_py": [-.28, .14, -.15]})
    assert authored_interior_frame(physics, receiver) is None
    physics, receiver = built({"top_site": [.04, .04, .3], "bottom_site": [-.04, -.04, 0.]})
    assert authored_interior_frame(physics, receiver) is None


def test_the_cavity_probe_counts_the_walls_and_whatever_is_already_inside():
    from types import SimpleNamespace

    mjcf = pytest.importorskip("dm_control.mjcf")

    from .transfer_geometry import native_interior_occupancy

    def scene(contents):
        root = mjcf.RootElement()
        source = root.worldbody.add("body", name="source", pos=[0., 0., .9])
        source.add("geom", name="source_geom", type="sphere", size=[.03], mass=1)
        for index, (position, size) in enumerate(contents):
            body = root.worldbody.add("body", name=f"part_{index}", pos=position)
            body.add("geom", type="box", size=size, mass=1)
        physics = mjcf.Physics.from_mjcf_model(root)
        subject = SimpleNamespace(geoms=[root.find("geom", "source_geom")])
        env = SimpleNamespace(physics=physics,
                              robot=SimpleNamespace(mjcf_model=mjcf.RootElement()))
        return env, subject

    # A cavity 200 mm across with 30 mm walls, and a source bounded by a 30 mm radius: its
    # envelope clears the walls by 70 mm at the middle.
    walls = [([-.13, 0., .9], [.03, .13, .13]), ([.13, 0., .9], [.03, .13, .13]),
             ([0., -.13, .9], [.13, .03, .13]), ([0., .13, .9], [.13, .03, .13])]
    interior = {"origin_xyz_m": [-.1, -.1, .8], "axis_extent_m": [.2, .2, .2],
                "axis_directions": [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], "authored_origin": True}
    geometry = {"receiver_authored_interior_m": interior, "source_collision_radius_upper_m": .03}
    env, subject = scene(walls)
    free = native_interior_occupancy(env, subject, object(), geometry)
    assert free["candidate_frame"] == "authored_interior_frame"
    assert free["candidate_xyz_m"] == [pytest.approx(0.), pytest.approx(0.), pytest.approx(.9)]
    assert free["scene_separation_lower_m"] == pytest.approx(.07) and free["candidate_obstacle_clearance"]
    # A plate already in the microwave is an obstacle, not a support: the same cavity with
    # something occupying its middle reports the overlap instead of free room.
    env, subject = scene([*walls, ([0., 0., .9], [.08, .08, .01])])
    occupied = native_interior_occupancy(env, subject, object(), geometry)
    assert occupied["scene_separation_lower_m"] < 0 and occupied["candidate_obstacle_clearance"] is None
    # And a receiver that states no cavity is not probed at all.
    assert native_interior_occupancy(env, subject, object(),
                                     {"source_collision_radius_upper_m": .03}) is None


def test_a_declared_anchor_says_where_to_measure_and_claims_nothing_else():
    from pathlib import Path

    from .receiver_interiors import PROFILE_VERSION, InteriorProfile
    from .transfer_evidence import declared_interior_anchor
    from .transfer_geometry import native_clearance_intervals

    profile = InteriorProfile({"version": PROFILE_VERSION, "source": "declared bench review",
                              "anchors": [{"asset_class": "BenchStand",
                                           "anchor_fraction_xyz": [.5, .5, .55],
                                           "review": "the room the frame leaves, probed free"}],
                              "refused": [{"asset_class": "BenchVase", "reason": "no room shown"}]})
    bounds = {"receiver_authored_key_site_bounds_m": [[-.2, -.1, .79], [.2, .1, .92]]}
    anchored = declared_interior_anchor(profile, type("BenchStand", (), {})(), bounds)
    assert anchored["candidate_xyz_m"] == [pytest.approx(0.), pytest.approx(0.), pytest.approx(.8615)]
    assert anchored["anchor_fraction_xyz"] == [.5, .5, .55]
    # A class the review refused, or one it never names, is not anchored at all.
    assert declared_interior_anchor(profile, type("BenchVase", (), {})(), bounds) is None
    assert declared_interior_anchor(None, type("BenchStand", (), {})(), bounds) is None
    assert declared_interior_anchor(profile, type("BenchStand", (), {})(), {}) is None

    # The fit then rests on the probe alone, and a positive margin proves it for the source's own
    # circumscribed bound. One declared point may not refute a fit, so a negative margin leaves it
    # open rather than reporting that the receiver will not take the source.
    geometry = {"declared_interior_anchor_m": anchored,
                "source_collision_radius_upper_m": .02, "source_collision_radius_lower_m": .015}
    probe = {"candidate_frame": "declared_interior_anchor", "unsupported_geometries": 0}
    fits = native_clearance_intervals(geometry, {**probe, "scene_separation_lower_m": .0045},
                                      "unclassified", tolerance_m=.0005)
    assert fits["opening"][0] == pytest.approx(.0035) and fits["placement_space"][0] == pytest.approx(.0035)
    blocked = native_clearance_intervals(geometry, {**probe, "scene_separation_lower_m": -.01},
                                         "unclassified", tolerance_m=.0005)
    assert blocked["opening"][0] < 0 < blocked["opening"][1]
    assert blocked["placement_space"][0] < 0 < blocked["placement_space"][1]
    # The two bases do not borrow each other's evidence.
    assert native_clearance_intervals(geometry, {**probe, "scene_separation_lower_m": .0045,
                                                 "candidate_frame": "authored_interior_frame"},
                                      "unclassified", tolerance_m=.0005) is None

    # And the shipped review: a tube stand is anchored, a vase is refused with its reason.
    shipped, _ = InteriorProfile.load(Path(__file__).parent / "vlabench_receiver_interiors.json")
    assert shipped.anchor("TubeStand") == (.5, .5, .55) and shipped.anchor("Vase") is None
    assert "collision meshes" in shipped.refused["Vase"]


def test_an_interior_review_refuses_a_claim_it_cannot_carry():
    from .receiver_interiors import PROFILE_VERSION, InteriorProfile

    def built(**changes):
        payload = {"version": PROFILE_VERSION, "source": "declared bench review",
                   "anchors": [{"asset_class": "BenchStand", "anchor_fraction_xyz": [.5, .5, .55],
                                "review": "probed free"}],
                   "refused": []}
        return InteriorProfile({**payload, **changes})

    built()
    for broken in ({"version": "other"}, {"source": " "}, {"anchors": []},
                   {"anchors": [{"asset_class": "BenchStand", "anchor_fraction_xyz": [.5, .5, 1.5],
                                 "review": "probed free"}]},
                   {"anchors": [{"asset_class": "BenchStand", "anchor_fraction_xyz": [.5, .5],
                                 "review": "probed free"}]},
                   {"anchors": [{"asset_class": "BenchStand", "anchor_fraction_xyz": [.5, .5, .55]}]},
                   {"refused": [{"asset_class": "BenchStand", "reason": "contradicts the anchor"}]}):
        with pytest.raises(ValueError):
            built(**broken)


def test_the_material_review_declares_what_the_references_transfer_and_no_more():
    from pathlib import Path

    from .material_evidence import MaterialProfile

    material, _ = MaterialProfile.load(Path(__file__).parent / "vlabench_transfer_materials.json")
    # The three pairs the benchmark's own reference plans transfer are declared: a grasped entity
    # poured into a flat container, a fruit placed on a plate, and a flower inserted into a vase.
    assert material.compatible("CommonGraspedEntity", "FlatContainer") is True
    assert material.compatible("Fruit", "Plate") is True
    assert material.compatible("CommonGraspedEntity", "Vase") is True
    # A tube stand is not among them. A tube resting in a rack would pass the review's own test of
    # inert rigid contact, but no reference plan transfers into one, so it stays a question.
    assert material.compatible("ChemistryTube", "TubeStand") is None
    assert material.compatible("NameTag", "TubeStand") is None
    # Nor is a receiver that is itself a loose object, or the thermal case the review excludes.
    assert material.compatible("ChemistryTube", "NameTag") is None
    assert material.compatible("Fruit", "Fruit") is None
    assert material.compatible("CommonGraspedEntity", "Stove") is None


def test_state_bound_pour_uses_new_fill_for_a_second_transfer_and_rejects_stale_volume():
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "pour", "params": {"target_container_name": 1}},
            {"name": "pour", "params": {"target_container_name": 1}}]
    state = digest("pour reset")
    steps = {i: _measured_transfer(plan, i, "jug", "cup", "open_container") for i in (1, 2)}
    measured = [{**steps[i], "rule": "pour_setup_ready", "facts": {"source_pourable": True},
                 "measurements": {"contents_compatible": True, "receiver_capacity_ml": 100,
                                  "receiver_contents_ml": fill, "transfer_ml": 35}}
                for i, fill in ((1, 40), (2, 75))]

    def verdicts(rows):
        evidence = SceneEvidence({"scene_sha256": state, "gripper": {"held": None, "capacity": 1},
                                  "observations": transfer_observations(steps, rows)})
        audit = audit_vlabench(plan, ["jug", "cup"], evidence, state, measured_prefixes=steps)
        return [item["status"] for item in audit.checks if item["rule"] == "pour_setup_ready"]

    assert verdicts(measured) == ["passed", "violated"]
    assert verdicts([measured[0], {**measured[1], "state_sha256": steps[1]["state_sha256"]}]) == ["passed", "unknown"]
    assert verdicts([measured[0], {**measured[1], "destination": "another cup"}]) == ["passed", "unknown"]


@pytest.mark.gpu2
@pytest.mark.parametrize("qpos,expected", [(0.1, "violated"), (0.6, "unknown"), (1.3, "passed")])
def test_access_uses_the_selected_native_hinge_position(qpos, expected):
    mjcf = pytest.importorskip("dm_control.mjcf")
    # This one reads the benchmark's own door class as well, so it wants the simulator installed
    # with its assets, not just a physics engine.
    container = pytest.importorskip("VLABench.tasks.components.container")
    ContainerWithDoor = container.ContainerWithDoor

    root = mjcf.RootElement()
    body = root.worldbody.add("body")
    joint = body.add("joint", name="door_hinge", type="hinge")
    body.add("geom", type="box", size=[.1, .1, .1], mass=1)
    physics = mjcf.Physics.from_mjcf_model(root)
    physics.bind(joint).qpos = [qpos]

    class BenchDoor(ContainerWithDoor):
        door_joint = joint
        closed_threshold = .25
        open_threshold = 1.0

    receiver = receiver_observation(object.__new__(BenchDoor), physics)
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "insert", "params": {"target_container_name": 1}}]
    step = {**_measured_transfer(plan, 1, "bowl", "receiver_01", receiver["receiver_kind"]), **receiver}
    reset = digest("reset")
    evidence = SceneEvidence({"scene_sha256": reset, "gripper": {"held": None, "capacity": 1},
                              "observations": transfer_observations({1: step})})
    audit = audit_vlabench(plan, ["bowl", "receiver_01"], evidence, reset, measured_prefixes={1: step})
    assert next(item for item in audit.checks if item["rule"] == "destination_accessible")["status"] == expected


def test_access_after_a_planned_open_uses_the_observed_state():
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "open_door", "params": {"target_entity_name": 1}},
            {"name": "insert", "params": {"target_container_name": 1}}]
    reset = digest("jammed door reset")
    step = _measured_transfer(plan, 2, "bowl", "cabinet", "enclosed_container")
    step["access_measurements"] = {"opening": .05, "closed_below": .15, "open_above": .8, "unit": "rad"}
    base = {"scene_sha256": reset, "gripper": {"held": None, "capacity": 1}}
    def access_check(audit):
        return next(item["status"] for item in audit.checks if item["rule"] == "destination_accessible")
    assert access_check(audit_vlabench(plan, ["bowl", "cabinet"], SceneEvidence(base), reset)) == "passed"
    evidence = SceneEvidence({**base, "observations": transfer_observations({2: step})})
    assert access_check(audit_vlabench(plan, ["bowl", "cabinet"], evidence, reset, measured_prefixes={2: step})) == "violated"
