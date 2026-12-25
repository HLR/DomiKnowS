"""Benchmark-specific providers for the shared planning evidence contract."""
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

from domiknows.embodiedAgent.evidence import PlanningEvidence, reset_context, supplement
from .affordance_evidence import AffordanceProfile, eai_entity_class
from .asset_ontology import AssetOntology, GRASP_SKILLS, APERTURE_SKILLS
from .audit import SceneEvidence
from .behavior_class_properties import BehaviorApertures
from .eai_class_properties import ClassProperties
from .eai_hand_evidence import qualify_hand_slots, hand_slot_scene
from .material_evidence import MaterialProfile
from .pour_evidence import PourProfile

# OpenMOSS/VLABench cf588fe, specific_entities/{common,mul_texture}_entities.py
GRASPABLE = {"Book", "Drink", "Toy", "Poker", "Painting", "Hammer", "BilliardBall", "Ingredient"}


@lru_cache(None)
def table(cls, name):
    return cls(json.loads(Path(__file__).with_name(name + ".json").read_text(encoding="utf8")))


@lru_cache(None)
def inventory():
    from test_regr.EmbodiedAgentInterface import observed_reward
    path = Path(observed_reward.__file__).parent / "scenes" / "empty_inventory.json"
    return json.loads(path.read_text(encoding="utf8"))["characters"]


def verified_reset(context):
    from test_regr.EmbodiedAgentInterface.observed_reward import _scene_observations
    goal = context.get("observed_goal")
    key = context.get("scene_key")
    scene = _scene_observations().get(key)
    if not scene or goal is None or context.get("behavior_initial_graph") is not None:
        return False
    initial = (context.get("planning_facts") or {}).get("initial_state")
    if initial != goal.policy_context()["planning_facts"]["initial_state"]:
        return False
    if goal.domain == "igibson":
        return "types" in scene
    return (goal.domain == "virtualhome" and key in inventory()
            and f"character_{inventory()[key]}" in scene.get("objects", ()))


def _eai(context, info):
    domain = getattr(context.get("observed_goal"), "domain", None)
    if domain not in ("virtualhome", "igibson"):
        return {}
    entities = context["entities"]
    ontology = table(AssetOntology, "eai_asset_kinds")
    rows = ontology.scene_rows(dict.fromkeys(entities))
    classes = {ontology.row_key(name) for name in entities}
    supplement(rows, {"static_action_affordances": table(
        AffordanceProfile, "eai_action_affordances").scene_rows({k: k for k in classes})})
    catalog = (table(ClassProperties, "eai_class_properties") if domain == "virtualhome"
               else table(BehaviorApertures, "behavior_class_apertures"))
    rows = catalog.extend_scene_rows(rows, entities)
    facts = context.get("planning_facts") or {}
    positive = (facts.get("initial_state") or {}).get("positive", ())
    apertures = {x[1] for x in positive if x[0] in ("open", "closed")}
    floor = {x[1] for x in positive if x[0] == "onfloor"}
    from test_regr.EmbodiedAgentInterface.reward import _normalize_name
    graph = context.get("behavior_initial_graph") or {}
    nodes = {_normalize_name(k): v for k, v in graph.get("nodes", {}).items()}
    instances = (context.get("simulator_snapshot") or {}).get("instances", {})
    actions = {(row["skill"], row["target"]): row for row in rows["static_action_affordances"]}
    # Explicit instance observations are more specific than class defaults.
    def declare(skill, target, value, source):
        actions[skill, target] = dict(target=target, skill=skill, supports_action=value, source=source)

    for name in entities:
        kind = eai_entity_class(name) or name
        if kind in {"sink", "faucet"}:
            info.water_controls.add(name)
        instance = instances.get(name, {})
        caps = nodes.get(name, {}).get("properties", ())
        if instance.get("slicer") is True or "slicer" in caps:
            info.tools.add(name)
        if "open" in caps or instance.get("openable") is True:
            apertures.add(name)
        if name in apertures:
            for skill in APERTURE_SKILLS:
                declare(skill, name, True, "Instance has an observed aperture state")
        if domain == "igibson" and kind == "door" and name in apertures:
            info.contact_only.add(name)
            for skill in GRASP_SKILLS:
                declare(skill, name, True, "BEHAVIOR portal manipulation, no transport")
        elif instance.get("fixed") is True:
            for skill in GRASP_SKILLS:
                declare(skill, name, False, "Fixed-base iGibson instance")
        elif domain == "igibson" and ontology.kind(kind) == "machine" and name in floor:
            # A floor-standing machine need not be mounted. Its mass and
            # graspability are unknown unless the instance specifies them.
            for skill in GRASP_SKILLS:
                info.uncertain_actions[skill, name] = "Unverified mounting of floor-standing machine"
        properties = facts.get("entity_properties", {}).get(name, {})
        for skill in GRASP_SKILLS:
            if (skill in ("left_grasp", "right_grasp") and name in info.assisted_grasp
                    and name not in info.contact_only and instance.get("fixed") is not True):
                eligible = info.assisted_grasp[name]
                prior = actions.get((skill, name))
                if not eligible or not prior or prior["supports_action"]:
                    info.uncertain_actions.pop((skill, name), None)
                    declare(skill, name, eligible, "iGibson reset body assisted-grasp eligibility")
            if type(properties.get("graspable")) is bool:
                info.uncertain_actions.pop((skill, name), None)
                declare(skill, name, properties["graspable"], "Observed instance graspability")
    # Sliced pieces exist in the native scene before the planner can address them.
    for name in info.assisted_grasp.keys() - set(entities):
        for skill in ("left_grasp", "right_grasp"):
            declare(skill, name, info.assisted_grasp[name], "iGibson bound piece assisted-grasp eligibility")
    rows["static_action_affordances"] = list(actions.values())
    return rows


def _visual(context, info, instruments=None):
    from test_regr.VLABenchAgentInterface.knowledge.physics_lcs import physics_requirement
    meta = context.get("safety_metadata") or {}
    types = {name: meta.get("classes", {}).get(name) for name in context["entity_table"]}
    from .receiver_contact import FLASK
    stock_wall = (any(tuple(part[:3]) == ("flask", "CommonContainer", FLASK)
                      for part in meta.get("geometry") or ())
                  and (instruments or {}).get("receiver_contact_profile") is None)
    if instruments is not None:
        from .audit import _index
        if (not meta.get("reset_sha256") or instruments.get("scene_sha256") != meta["reset_sha256"]
                or instruments.get("modified") is not False or context.get("simulator_snapshot") is not None):
            raise ValueError("Planning measurements require the original matching VLABench reset")
        if instruments.get("interaction_model") == "aqueous-v1":
            from .stock_flask import bind_stock
            instruments, _ = bind_stock(instruments, meta["geometry"])
        elif stock_wall:
            # Dropping the interaction model cannot turn a bare flag into evidence.
            instruments = dict(instruments, pours=[
                dict(row, material_compatible=None)
                if row["destination"] == "flask" and types.get(row["subject"]) == "ChemistryTube"
                and row.get("material_compatible") is not False else row
                for row in instruments.get("pours", ())])
        info.pours = _index(instruments.get("pours", ()), lambda r: (
            r["operation"], r["prefix_sha256"], r["subject"], r["destination"]))
        for row in info.pours.values():
            if (row["action"] != "pour" or not types.get(row["subject"]) or not types.get(row["destination"])
                    or row["subject"] == row["destination"]):
                raise ValueError("Unbound VLABench pour measurement")
    ontology = table(AssetOntology, "vlabench_asset_kinds")
    rows = ontology.scene_rows({k: "CommonGraspedEntity" if v in GRASPABLE else v
                                for k, v in types.items()})
    supplement(rows, {"static_action_affordances": table(
        AffordanceProfile, "vlabench_action_affordances").scene_rows(types)})
    supplement(rows, table(PourProfile, "vlabench_pour_contents").scene_rows({k: k for k in types}))
    material = table(MaterialProfile, "vlabench_transfer_materials")
    support = table(MaterialProfile, "planning_materials")
    info.sources["materials"] = material.source
    from domiknows.embodiedAgent.simulator import bind_assets
    catalog = table(dict, "native_catalog")
    if instruments is not None and "panel_probe" in instruments:
        from domiknows.embodiedAgent.simulator import finite_vector
        probe = instruments["panel_probe"]
        buttons = {k for k, kind in types.items() if kind == "Button"}
        readings = probe.get("readings")
        if (not meta.get("panel") or probe.get("panel") != meta["panel"] or not buttons
                or not isinstance(readings, dict) or readings.keys() != buttons
                or any(not finite_vector(v, 3) or type(v[0]) is not int or v[0] < 0 or v[1] > v[2]
                       for v in readings.values())):
            raise ValueError("Invalid native touch probe for this panel")
        catalog = dict(catalog, panels={meta["panel"]: readings})
    bind_assets(info, meta, types, catalog)
    from domiknows.embodiedAgent.placement import bind_scene
    if context.get("simulator_snapshot") is None:
        info.placement = bind_scene(meta, types, table(dict, "placement_catalog"))
        info.hull_path = Path(__file__).with_name("native_hulls.npz")
    for target, native in types.items():
        contains = ontology.can_contain(target, native)
        if contains is not None:
            info.containers[target] = contains
        for source, cls in types.items():
            value = material.compatible(cls, native)
            if value is None:
                value = support.compatible(cls, native)
                if value is not None:
                    info.sources[source, target] = support.source
            if stock_wall and value is True and target == "flask" and cls == "ChemistryTube":
                continue
            if value is not None:
                info.materials[source, target] = value
    selection = meta.get("physics_selection")
    # Explicit, entity-bound measurements from the metadata-assisted loader.
    measured = (context.get("planning_facts") or {}).get("physics_selection") or {}
    if (selection and measured.get("property") == "reflectance_fraction"
            and measured.get("candidates") == selection.get("candidates")
            and measured.get("phrases") == selection.get("phrases")
            and all(measured.get("measurements", {}).get(k) is not None for k in selection["candidates"])):
        selection = measured
    snapshot = context.get("simulator_snapshot") or {}
    if instruments is not None and "reflectance" in instruments:
        if meta.get("task") != "reflection_qa" or not selection:
            raise ValueError("Reflectance requires a reflection panel")
        snapshot = {"panel": meta["panel"], "reflectance": instruments["reflectance"]}
    if selection and meta.get("task") == "reflection_qa" and snapshot.get("reflectance"):
        values = snapshot["reflectance"]
        if (not meta.get("panel") or snapshot.get("panel") != meta["panel"]
                or not values.keys() <= set(selection["candidates"])):
            raise ValueError("Reflection measurements belong to another panel")
        readings = dict(selection.get("measurements", {}))
        for button, value in values.items():
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError("Invalid mirror observation")
            if readings.get(button) not in (None, value):
                raise ValueError("Conflicting observer readings")
            readings[button] = value
        selection = dict(selection, measurements=readings)
    if (selection and meta["task"] == context.get("task")
            and meta["instruction"] == context.get("instruction")):
        requirement = physics_requirement({"physics_selection": selection}, meta["task"])
        choices = {n: requirement.check(SimpleNamespace(action="press", subject=n)).satisfied
                   for n in selection["candidates"]}
        if list(choices.values()).count(True) == 1 and None not in choices and choices.keys() <= types.keys():
            info.control_choices = choices
            info.sources["control"] = "Input components and qualitative physics selection"
    return rows


@lru_cache(None)
def _aperture_resets():
    return json.loads(Path(__file__).with_name("igibson_resets.json").read_text(encoding="utf8"))["resets"]


@lru_cache(None)
def _grasp_resets():
    return json.loads(Path(__file__).with_name("igibson_grasps.json").read_text(encoding="utf8"))["resets"]


def planning_evidence(domain, context, owner, *, instruments=None, reconstruction=None,
                      igibson_capabilities=None):
    info = PlanningEvidence()
    if igibson_capabilities is not None and (
            domain != "eai" or not verified_reset(context)
            or context["observed_goal"].domain != "igibson"
            or context.get("simulator_snapshot") is not None or instruments is not None):
        raise ValueError("iGibson capabilities require an isolated verified benchmark reset")
    if reconstruction is not None:
        from domiknows.embodiedAgent.unity.reconstruction import Reconstruction
        if (domain != "eai" or instruments is not None or not isinstance(reconstruction, Reconstruction)
                or getattr(context.get("observed_goal"), "domain", None) != "virtualhome"
                or context.get("simulator_snapshot") is not None or not verified_reset(context)):
            raise ValueError("Reconstruction requires a verified VirtualHome logical reset")
    if domain == "eai":
        from domiknows.embodiedAgent.simulator import bind_inventory, reset_apertures
        from test_regr.EmbodiedAgentInterface.observed_reward import _scene_observations
        snapshot = context.get("simulator_snapshot")
        if snapshot is not None:
            context = bind_inventory(context, snapshot)
            if getattr(context.get("observed_goal"), "domain", None) == "igibson":
                for name, row in snapshot.get("assisted_grasp", {}).items():
                    if name not in context["entities"] or type(row["enabled"]) is not bool:
                        raise ValueError("Unbound assisted grasp observation")
                    info.assisted_grasp[name] = row["enabled"]
        elif verified_reset(context):
            context = reset_context(context, True)
            if context["observed_goal"].domain == "igibson":
                scene = _scene_observations()[context["scene_key"]]
                context = reset_apertures(context, _aperture_resets(), scene)
                from domiknows.embodiedAgent.instruments import bind_grasps
                info.assisted_grasp = bind_grasps(context, scene, _grasp_resets())
        if igibson_capabilities is not None:
            from .igibson_capabilities import capabilities
            from domiknows.embodiedAgent.instruments import grasp_catalog
            key = context["scene_key"]
            containers, openings = capabilities(key, scene, igibson_capabilities)
            samples = [r for r in igibson_capabilities["records"] if r.get("sensor") == "assisted_grasp"]
            measured = bind_grasps(context, scene, grasp_catalog({key: scene}, samples))
            for name, enabled in measured.items():
                if info.assisted_grasp.setdefault(name, enabled) != enabled:
                    raise ValueError("Contradictory iGibson assisted grasp observation")
        rows = _eai(context, info)
        if igibson_capabilities is not None:
            info.containers.update(dict.fromkeys(containers.intersection(context["entities"]), True))
            from .igibson_capabilities import fixed_mouth, slicer_tools
            info.tools.update(slicer_tools(scene, igibson_capabilities, context["entities"]))
            present = {row["entity"] for row in rows["static_entity_facts"]}
            for record in igibson_capabilities["records"]:
                name = record.get("receiver")
                if (record.get("sensor") == "rigid_mouth" and name in info.containers
                        and name not in openings and name not in present and fixed_mouth(record)):
                    rows["static_entity_facts"].append(dict(
                        entity=name, encloses=False, source="iGibson fixed open cavity, no closure joints"))
                    present.add(name)
            supplement(rows, {"static_action_affordances": [
                dict(skill=skill, target=name, supports_action=True, source="iGibson Open joint range")
                for name in sorted(openings.intersection(context["entities"]))
                for skill in sorted(APERTURE_SKILLS)]})
        if not rows:
            return context, SceneEvidence({})
        if getattr(owner, "_qualified_world", None) is not owner.world:
            owner._qualified_hand_slots = qualify_hand_slots(owner.world)
            owner._qualified_world = owner.world
        scene_data = dict(hand_slot_scene(context, owner._qualified_hand_slots), domain=domain)
        if instruments is not None:
            if (instruments.get("scene_sha256") != scene_data["scene_sha256"]
                    or instruments.get("modified") is not False):
                raise ValueError("Physical instruments require the original matching EAI scene")
            engine = {"igibson": "igibson", "virtualhome": "unity"}[context["observed_goal"].domain]
            if "unity" in instruments:
                from domiknows.embodiedAgent.unity.session import bind_unity
                instruments = bind_unity(engine, scene_data["scene_sha256"], context["entities"], instruments)
            for record in instruments.get("observations", ()):
                trace = record.get("measurements", {}).get("physical", {}).get("controller")
                if trace is not None and (trace.get("engine") != engine
                                          or trace.get("scene_sha256") != scene_data["scene_sha256"]):
                    raise ValueError("Controller trace belongs to another engine or scene")
                if (set(record.get("measurements", {})) != {"physical"}
                        or "facts" in record or not record.get("state_sha256")):
                    raise ValueError("Expected state-bound physical measurements only")
            scene_data["observations"] = instruments.get("observations", ())
        evidence = SceneEvidence(scene_data)
        if igibson_capabilities is not None:
            from .igibson_capabilities import physical_grip
            for record in igibson_capabilities["records"]:
                if record.get("sensor") == "physical_hand":
                    evidence.friction_grasps.add(physical_grip(record, context["entities"]))
        if reconstruction is not None:
            evidence.controller = reconstruction.bind(context["scene_key"], evidence.scene_hash)
            evidence.has_state_bound_measurements = True
        if instruments is not None and instruments.get("preflight") is not None:
            from domiknows.embodiedAgent.controller import ControllerProvider
            preflight = instruments["preflight"]
            if "trial" in instruments:
                from domiknows.embodiedAgent.physical_recovery import RecoveryPlanner
                preflight = RecoveryPlanner(preflight, instruments["trial"],
                                            max_attempts=instruments.get("max_attempts", 12))
            evidence.controller = ControllerProvider(engine, evidence.scene_hash, preflight)
            evidence.has_state_bound_measurements = True
    else:
        rows = _visual(context, info, instruments)
        evidence = SceneEvidence({})
    evidence.planning = info
    evidence.action_affordances = evidence._static_affordances(rows["static_action_affordances"])
    for key, source in info.uncertain_actions.items():
        evidence.action_affordances[key] = ({}, source)
    evidence.transfer_pairs = evidence._static_pairs(rows["static_transfer_pairs"])
    evidence.entity_facts = evidence._static_entity_facts(rows["static_entity_facts"])
    return context, evidence
