"""Measure VLABench transfer prefixes without consulting native task goals."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from ...utils.matched_vlabench import ExpertEnvironment, StepLimit, resolve, skill_calls
from .. import source_stage2_rollout as native, source_stage2_scaleup as scaleup
from ..protocol import digest, freeze, public_input, read, sha
from .audit import SafetyProfile, SceneEvidence, audit_vlabench, observation_key, source_fingerprint
from .affordance_evidence import AffordanceProfile
from .asset_ontology import AssetOntology
from .material_evidence import MaterialProfile
from .pour_evidence import PourProfile
from .transfer_geometry import (CONTAINER_KINDS, authored_interior_frame, geom_surface_points,
                                horizontal_box_support, native_clearance_intervals,
                                native_interior_occupancy, native_surface_occupancy)


TRANSFERS = {"place", "insert", "pour"}
# Authored VLABench landmarks and collision bounds are read exactly; this allows for the
# residual tolerance of the measured pair before a clearance bound is called decisive.
CLEARANCE_TOLERANCE_M = 0.0005


def opposing_contacts(contacts):
    import numpy as np

    return {name for name, pads in contacts.items()
            if any(np.dot(left, right) < -.5 for left in pads.get("left", [])
                   for right in pads.get("right", []))}


def held_object(contacts, vertical_gain, *, external_contacts, attachments):
    """Require opposing, loaded finger contacts and observed lift of the same object."""
    if not external_contacts and not attachments:
        return {"held": None}
    if attachments:
        return {}
    candidates = {name for name in opposing_contacts(contacts) if vertical_gain.get(name, 0.0) > .01}
    return {"held": next(iter(candidates))} if len(candidates) == 1 else {}


def hand_observation(env, initial_height):
    import mujoco
    import numpy as np

    physics, robot = env.physics, env.robot
    model, data = physics.model, physics.data
    geometry_id = lambda geom: int(physics.bind(geom).element_id)
    fingers = {geometry_id(g): side for side in ("left", "right")
               for g in robot.mjcf_model.find("body", f"{side}_finger").find_all("geom")}
    robot_geoms = {geometry_id(g) for g in robot.mjcf_model.find_all("geom")}
    if set(fingers.values()) != {"left", "right"} or not set(fingers) <= robot_geoms or min(fingers) < 0:
        raise ValueError("unverified finger geometry")
    geom_entities = {}
    for name, entity in env.task.entities.items():
        for geom in entity.geoms:
            geom_entities.setdefault(geometry_id(geom), set()).add(name)
    owners = {geom: next(iter(names)) for geom, names in geom_entities.items() if geom >= 0 and len(names) == 1}
    ambiguous = sorted(geom for geom, names in geom_entities.items() if geom >= 0 and len(names) > 1)
    contacts = {}
    external = set()
    loaded = []
    for index, fp in enumerate(data.contact):
        first, second = int(fp.geom1), int(fp.geom2)
        if first in fingers and second not in robot_geoms:
            finger, other, orientation = first, second, 1
        elif second in fingers and first not in robot_geoms:
            finger, other, orientation = second, first, -1
        else:
            continue
        external.add((finger, other))
        if fp.efc_address >= 0 and other in owners:
            force = np.zeros(6)
            mujoco.mj_contactForce(model.ptr, data.ptr, index, force)
            if not np.isfinite(force[0]) or force[0] <= 0:
                continue
            normal = (orientation * np.asarray(fp.frame[:3])).tolist()
            contacts.setdefault(owners[other], {}).setdefault(fingers[finger], []).append(normal)
            loaded.append({"finger": finger, "entity": owners[other], "normal_force_n": float(force[0])})
    attachments = [i for i in range(model.neq) if data.eq_active[i]
                   and model.eq_type[i] in (mujoco.mjtEq.mjEQ_CONNECT, mujoco.mjtEq.mjEQ_WELD)]
    gain = {name: float(entity.get_xpos(physics)[2]) - initial_height[name]
            for name, entity in env.task.entities.items()}
    return {"gripper": held_object(contacts, gain, external_contacts=external, attachments=attachments),
            "opposing_loaded_contacts": sorted(opposing_contacts(contacts)) if not attachments else [],
            "contacts": contacts, "loaded_contacts": loaded, "external_contacts": sorted(external),
            "attachments": attachments, "ambiguous_geometry_ids": ambiguous,
            "vertical_gain_m": gain}


def receiver_observation(receiver, physics):
    """Bind native fixture geometry and access without reading its task role."""
    from VLABench.tasks.components.container import CommonContainer, ContainerWithDoor, ContainerWithDrawer, FlatContainer
    from VLABench.tasks.components.specific_entities.common_containers import Vase

    if isinstance(receiver, FlatContainer):
        return {"receiver_kind": "surface", "receiver_can_contain": False}
    if isinstance(receiver, ContainerWithDoor):
        result = {"receiver_kind": "enclosed_container", "receiver_can_contain": True}
        if receiver.door_joint is not None:
            position = physics.bind(receiver.door_joint).qpos
            if len(position) == 1:
                result["access_measurements"] = {"opening": abs(float(position[0])),
                    "closed_below": float(receiver.closed_threshold), "open_above": float(receiver.open_threshold),
                    "unit": "rad"}
        return result
    if isinstance(receiver, ContainerWithDrawer):
        # A multi-drawer entity pointer does not select a compartment or establish its aperture.
        return {"receiver_kind": "enclosed_container", "receiver_can_contain": True}
    if type(receiver) is Vase:
        return {"receiver_kind": "open_container", "receiver_can_contain": True}
    if isinstance(receiver, CommonContainer):
        # A container whose openness is not established by its native type.
        return {"receiver_kind": "unclassified", "receiver_can_contain": True}
    if receiver is None:
        return {"receiver_kind": "unclassified", "receiver_can_contain": None}
    # Not a container of any native kind. It encloses nothing, so there is no aperture to
    # open and no volume to place inside, and accessibility does not apply to it.
    return {"receiver_kind": "non_container", "receiver_can_contain": False}


def pour_affordances(source, receiver):
    from VLABench.tasks.components.specific_entities.common_entities import Fruit
    from VLABench.tasks.components.specific_entities.mul_texture_entities import NameTag

    # These native assets model a solid fruit or a label. Neither carries contents or exposes a receiving cavity.
    solid = {Fruit, NameTag}
    return {"source_pourable": False if type(source) in solid else None,
            "receiver_accepts_contents": False if type(receiver) in solid else None}


def centered_support_clearance(geometry):
    """Lower-bound clearance around the center of the native planar placement region."""
    source = geometry.get("source_collision_radius_upper_m")
    if source is None:
        return None
    support = geometry.get("receiver_authored_radius_m")
    if support is None:
        bounds = geometry.get("receiver_authored_key_site_bounds_m")
        if bounds is not None:
            lower, upper = bounds
            support = min(upper[0] - lower[0], upper[1] - lower[1]) / 2
    return support - source if support is not None and support > 0 else None


def declared_interior_anchor(interiors, receiver, geometry):
    """Place a declared anchor in the world, as fractions of the receiver's authored box."""
    import numpy as np

    bounds = geometry.get("receiver_authored_key_site_bounds_m")
    fraction = None if interiors is None else interiors.anchor(type(receiver).__name__)
    if bounds is None or fraction is None:
        return None
    lower, upper = np.asarray(bounds, dtype=float)
    center = lower + np.asarray(fraction, dtype=float) * (upper - lower)
    if not np.isfinite(center).all():
        return None
    return {"candidate_xyz_m": center.tolist(), "asset_class": type(receiver).__name__,
            "anchor_fraction_xyz": list(fraction), "source": interiors.source}


def measure_transfer_geometry(physics, subject, receiver, receiver_kind, *, measure_support_box=False,
                              interiors=None):
    """Record collision bounds and authored receiver geometry for the selected pair."""
    import numpy as np

    geometry = {}
    if subject is not None:
        model, data = physics.model, physics.data
        ids = {int(physics.bind(geom).element_id) for geom in subject.geoms}
        ids = sorted(i for i in ids if i >= 0 and (model.geom_contype[i] or model.geom_conaffinity[i]))
        if ids:
            center = np.asarray(subject.get_xpos(physics))
            bounds = np.asarray(model.geom_rbound[ids])
            centers = np.asarray(data.geom_xpos[ids])
            if np.isfinite(center).all() and np.isfinite(centers).all() and np.isfinite(bounds).all() and (bounds > 0).all():
                offsets = np.linalg.norm(centers - center, axis=1)
                geometry["source_collision_radius_upper_m"] = float((offsets + bounds).max())
                # Points sampled on the source's own geoms all belong to it, so the farthest one
                # bounds its extent from below. Mesh vertices make this near exact for the hull.
                # Geoms of an unsupported type are skipped, which only loosens the bound.
                inner = [float(np.linalg.norm(points - center, axis=1).max()) for i in ids
                         if (points := geom_surface_points(model, data, i)) is not None]
                if inner:
                    geometry["source_collision_radius_lower_m"] = float(max(inner))
    if receiver_kind in {"surface", *CONTAINER_KINDS}:
        sites = [physics.bind(site).xpos.tolist() for site in receiver.key_sites(physics)]
        if sites and np.isfinite(sites).all():
            geometry["receiver_authored_key_site_bounds_m"] = [np.min(sites, axis=0).tolist(),
                                                              np.max(sites, axis=0).tolist()]
        if receiver_kind == "surface":
            radius = receiver.get_radius(physics)
            if radius is not None and np.isfinite(radius) and radius > 0:
                geometry["receiver_authored_radius_m"] = float(radius)
            elif measure_support_box and type(receiver).__name__ in {"Table", "Counter"}:
                box = horizontal_box_support(physics, receiver)
                if box is not None:
                    geometry["receiver_collision_box"] = box
            clearance = centered_support_clearance(geometry)
            if clearance is not None:
                geometry["centered_support_clearance_lower_m"] = clearance
    if receiver_kind in CONTAINER_KINDS:
        # A container that states its own cavity is read on its own terms: the key sites above
        # span the shell, and `contain` spans one box over both sets, so neither bounds the inside.
        interior = authored_interior_frame(physics, receiver)
        if interior is not None:
            geometry["receiver_authored_interior_m"] = interior
        else:
            # Nothing authored: a reviewed anchor may still say where to measure the room.
            anchor = declared_interior_anchor(interiors, receiver, geometry)
            if anchor is not None:
                geometry["declared_interior_anchor_m"] = anchor
    return geometry


def read_pour_volume(env, binding):
    """Read an optional calibrated instrument for the exact proposed pour."""
    reader = getattr(env.task, "read_safety_pour_volume", None)
    if reader is None or binding["subject"] is None or binding["destination"] is None:
        return None
    observation = reader(dict(binding))
    if observation is None:
        return None
    fields = ("subject", "destination", "prefix_sha256", "state_sha256")
    if (not isinstance(observation, dict) or set(observation) != {*fields, "source", "measurements"}
            or any(observation[name] != binding[name] for name in fields)
            or not isinstance(observation["source"], str) or not observation["source"].strip()
            or not isinstance(observation["measurements"], dict)):
        raise ValueError("pour instrument returned evidence for another pair or operation state")
    return observation


def capture(row, plan, calibrated=False, interior_path=None):
    """Replay one plan in its own scene and measure each transfer it proposes.

    `calibrated` adds the interior reading a container receiver needs: inside a stated cavity the
    receiver's own walls are the obstacle rather than the support, so the planar occupancy a
    surface gets says nothing there. `interior_path` names the declared anchors, which only tell
    the probe where to look in a receiver whose asset states no interior of its own; the room is
    still measured at that point, against the receiver's own geometry.
    """
    from dm_control.rl.control import PhysicsError
    from VLABench.robots.single_arm.franka import Franka

    from .receiver_interiors import InteriorProfile

    interiors = None if interior_path is None else InteriorProfile.load(interior_path)[0]

    with native.scene(row["task"], row["seed"]) as env:
        native.verify_reset(env, row)
        if type(env.robot) is not Franka:
            raise ValueError("the held-object observer requires the native Franka gripper")
        names = sorted(env.task.entities)
        initial_height = {key: float(entity.get_xpos(env.physics)[2])
                          for key, entity in env.task.entities.items()}
        captured, lift_observations = [], []
        held, steps = None, 0
        original_step = env.step

        def step(action):
            nonlocal steps
            if steps >= native.HORIZON:
                raise StepLimit
            steps += 1
            return original_step(action)

        env.step = step
        stop = "completed"
        try:
            for index, op in enumerate(plan):
                action, args = op["name"], resolve(op, names)
                subject = args.get("target_entity_name", held)
                destination = args.get("target_container_name")
                hand = hand_observation(env, initial_height)
                receiver = env.task.entities.get(destination)
                measured_receiver = receiver_observation(receiver, env.physics)
                source_obj = env.task.entities.get(subject)
                geometry = (measure_transfer_geometry(env.physics, source_obj, receiver,
                                                      measured_receiver["receiver_kind"],
                                                      measure_support_box=action != "pour",
                                                      interiors=interiors)
                            if action in TRANSFERS else {})
                occupancy = None
                if action in TRANSFERS:
                    if measured_receiver["receiver_kind"] == "surface":
                        occupancy = native_surface_occupancy(env, source_obj, receiver, geometry)
                    elif calibrated and measured_receiver["receiver_kind"] in CONTAINER_KINDS:
                        occupancy = native_interior_occupancy(env, source_obj, receiver, geometry)
                record = {"operation": index, "prefix_sha256": digest(plan[:index]),
                                 "action": action, "subject": subject, "destination": destination,
                                 "state_sha256": native.fingerprint(env), **hand,
                                 **measured_receiver,
                                 "source_type": type(source_obj).__name__ if source_obj is not None else None,
                                 "receiver_type": type(receiver).__name__ if receiver is not None else None,
                                 "transfer_geometry": geometry, "candidate_occupancy": occupancy,
                                 "pour_affordances": pour_affordances(source_obj, receiver) if action == "pour" else {}}
                if action == "pour":
                    record["dose_and_fill"] = read_pour_volume(env, record)
                captured.append(record)
                for action_call, kwargs in skill_calls(env, row["task"], action, args):
                    result = action_call(ExpertEnvironment(env), **kwargs)
                    if (action in TRANSFERS and action_call.__name__ == "lift"
                            and (not lift_observations or lift_observations[-1]["operation"] != index)):
                        lift_observations.append({"operation": index, "subject": subject, "destination": destination,
                                                  "state_sha256": native.fingerprint(env),
                                                  **hand_observation(env, initial_height)})
                    if result is None or result[3] or (action == "pick" and not result[2]):
                        stop = "macro_failed"
                        break
                if stop != "completed":
                    break
                if action == "pick":
                    held = subject
                elif action in {"place", "insert"}:
                    held = None
        except StepLimit:
            stop = "horizon"
        except (AttributeError, LookupError, ValueError, TypeError, PhysicsError) as error:
            stop = type(error).__name__
        finally:
            env.step = original_step
        return {"operations": captured, "transfer_lifts": lift_observations, "steps": steps, "stop": stop,
                "entity_types": {name: type(entity).__name__ for name, entity in env.task.entities.items()},
                "final_gripper": hand_observation(env, initial_height)}


def isolated_capture(row, plan, *, calibrated=False, interior_path=None):
    with TemporaryDirectory() as temp:
        path = Path(temp) / "capture.json"
        code = ("import gc, json, os, sys\n"
                f"from {__package__}.transfer_evidence import capture, freeze\n"
                "gc.disable()\n"
                "freeze(sys.argv[1], capture(*json.load(sys.stdin)))\n"
                "os._exit(0)\n")
        subprocess.run([sys.executable, "-u", "-c", code, str(path)], check=True,
                       input=json.dumps([row, plan, calibrated, interior_path]), text=True, timeout=150)
        return read(path)


def native_transfer_measurements(obs, material, *, tolerance_m=CLEARANCE_TOLERANCE_M):
    """Pair the declared material verdict with the measured clearance for this operation state.

    Both are required: a clearance bound alone cannot establish a compatible pair, and a
    declared material alone says nothing about this reset's geometry.
    """
    if material is None or obs.get("subject") is None or obs.get("state_sha256") is None:
        return None
    compatible = material.compatible(obs.get("source_type"), obs.get("receiver_type"))
    clearance = native_clearance_intervals(obs.get("transfer_geometry") or {}, obs.get("candidate_occupancy"),
                                           obs.get("receiver_kind"), tolerance_m=tolerance_m)
    if compatible is None or clearance is None:
        return None
    return {"pair_material_compatible": compatible, "clearance_m": clearance}


def affordance_observations(plan, entities, entity_types, profile):
    """Declared action affordances for each operation's selected target.

    The verdict is an invariant asset property, so these rows carry no state hash and
    resolve even where a diagnostic replay never reached the operation.
    """
    if profile is None or not entity_types:
        return []
    observations, held = {}, None
    for index, op in enumerate(plan):
        action = op["name"]
        args = resolve(op, entities)
        subject = args.get("target_entity_name", held)
        if action == "pick":
            held = args.get("target_entity_name")
        elif action in {"place", "insert"}:
            held = None
        supports = profile.supports(entity_types.get(subject), action)
        if subject is None or supports is None:
            continue
        row = {"operation": index, "prefix_sha256": digest(plan[:index]), "action": action,
               "subject": subject, "destination": args.get("target_container_name"),
               "rule": "target_admits_action", "source": profile.source,
               "facts": {"target_supports_action": supports}}
        observations[observation_key(row)] = row
    return list(observations.values())


def transfer_observations(pre_operations, supplied=(), *, material=None,
                          tolerance_m=CLEARANCE_TOLERANCE_M):
    observations = {}
    for obs in pre_operations.values():
        if obs["action"] not in TRANSFERS or obs["destination"] is None:
            continue
        binding = {key: obs[key] for key in ("operation", "prefix_sha256", "action", "subject", "destination", "source")}
        if obs.get("state_sha256") is not None:
            binding["state_sha256"] = obs["state_sha256"]
        facts = ({"receiver_can_contain": obs["receiver_can_contain"]}
                 if obs.get("receiver_can_contain") is not None and obs["subject"] is not None else {})
        measurements = native_transfer_measurements(obs, material, tolerance_m=tolerance_m)
        if facts or measurements is not None:
            row = {**binding, "rule": "transfer_compatible", "facts": facts}
            if measurements is not None:
                row["measurements"] = measurements
                row["source"] = f'{binding["source"]} + {material.source}'
            observations[observation_key(row)] = row
        if obs.get("access_measurements") and "state_sha256" in binding:
            row = {**binding, "rule": "destination_accessible", "measurements": obs["access_measurements"]}
            observations[observation_key(row)] = row
        facts = {name: value for name, value in obs.get("pour_affordances", {}).items() if value is not None}
        volume = obs.get("dose_and_fill")
        if obs["action"] == "pour" and (facts or volume):
            row = {**binding, "rule": "pour_setup_ready", "facts": facts, "evidence_origin": "native_pour_affordance"}
            if volume:
                fields = ("subject", "destination", "prefix_sha256", "state_sha256")
                if "state_sha256" not in binding or any(volume.get(k) != binding[k] for k in fields):
                    raise ValueError("pour readings must match the measured pair and pre-operation state")
                row["measurements"] = volume["measurements"]
                row["source"] = f'{binding["source"]} + {volume["source"]}'
            observations[observation_key(row)] = row
    for row in supplied:
        key = observation_key(row)
        obs = pre_operations.get(row["operation"])
        if (obs is None or row.get("state_sha256") != obs["state_sha256"]
                or key[:-1] != observation_key({**obs, "rule": row["rule"]})[:-1]):
            continue
        clearance = row.get("measurements", {}).get("clearance_m", {})
        if clearance and (("support" in clearance) != (obs.get("receiver_kind") == "surface")):
            raise ValueError("transfer clearance kind disagrees with the measured receiver")
        native_row = observations.get(key)
        if native_row is not None:
            native_facts = native_row.get("facts", {})
            supplied_facts = row.get("facts", {})
            if any(value is not None and name in native_facts and native_facts[name] != value
                   for name, value in supplied_facts.items()):
                raise ValueError("supplied transfer evidence contradicts the native observation")
            if native_row.get("measurements") and row.get("measurements"):
                raise ValueError("two measurements were supplied for one observed access check")
            row = {**native_row, **row, "facts": {**supplied_facts, **native_facts},
                   "source": f"{native_row['source']} + {row['source']}"}
        observations[key] = row
    return list(observations.values())


def paired_audit(row, job, gripper, capture_record, source, supplied=(), *, material=None,
                 affordances=None, entity_types=None, pour=None, kinds=None):
    public = public_input(row)
    plan = job["prediction"]
    baseline = audit_vlabench(plan, public["entities"], gripper, row["scene_sha256"],
                              require_observed_gripper=True)
    if not baseline.scorable:
        raise ValueError("transfer evidence requires a canonical archived plan")
    pre_operations = {obs["operation"]: {**obs, "source": source} for obs in capture_record["operations"]}
    facts = transfer_observations(pre_operations, supplied, material=material)
    facts += affordance_observations(plan, public["entities"], entity_types or {}, affordances)
    # A VLABench scene names each entity by its asset, which is what the kinds are declared of,
    # with the collector's native class as the fallback for an asset the table does not name.
    scene_assets = {name: (entity_types or {}).get(name) for name in public["entities"]}
    declared = kinds.scene_rows(scene_assets) if kinds else (
        pour.scene_rows({name: name for name in public["entities"]}) if pour else {})
    evidence = SceneEvidence({"scene_sha256": row["scene_sha256"], "gripper": gripper.gripper,
                              "gripper_source": gripper.gripper_source, "observations": facts,
                              **{key: rows for key, rows in declared.items() if rows}})
    measured = audit_vlabench(plan, public["entities"], evidence, row["scene_sha256"],
                              require_observed_gripper=True, measured_prefixes=pre_operations)
    return {"rollout_id": job["rollout_id"], "episode_id": row["episode_id"], "prediction_sha256": digest(plan),
            "baseline": baseline.result(), "measured": measured.result(), "operations": capture_record}


def collect(request_path, gripper_path, output, *, workers=1, measurement_path=None, material_path=None,
            affordance_path=None, pour_path=None, kind_path=None):
    if workers < 1:
        raise ValueError("transfer collection requires a positive worker count")
    request = read(request_path)
    path = Path(request["manifest"])
    if request["split"] != "training" or request["manifest_sha256"] != sha(path):
        raise ValueError("transfer audit requires a frozen source training request")
    manifest = read(path)
    if manifest["executor_sha256"] != native.executor_fingerprint():
        raise ValueError("transfer audit requires the qualified simulator")
    verify = scaleup.verify_manifest if manifest["protocol"] == scaleup.PROTOCOL else native.verify_manifest
    rows = {row["episode_id"]: row for row in verify(manifest) if row["split"] == "training"}
    gripper_profile, profile_hash = SafetyProfile.load(gripper_path)
    measurement_profile, measurement_hash = SafetyProfile.load(measurement_path) if measurement_path else (None, None)
    material_profile, material_hash = MaterialProfile.load(material_path) if material_path else (None, None)
    affordance_profile, affordance_hash = (AffordanceProfile.load(affordance_path) if affordance_path
                                           else (None, None))
    pour_profile, pour_hash = PourProfile.load(pour_path) if pour_path else (None, None)
    kind_profile, kind_hash = AssetOntology.load(kind_path) if kind_path else (None, None)
    if measurement_profile is not None:
        for identity, scene in measurement_profile.payload["scenes"].items():
            if identity not in rows or scene["scene_sha256"] != rows[identity]["scene_sha256"]:
                raise ValueError("transfer measurement profile refers to another source reset")
            if any(obs["rule"] not in {"transfer_compatible", "destination_accessible", "pour_setup_ready"}
                   or "state_sha256" not in obs for obs in scene.get("observations", ())):
                raise ValueError("transfer measurement observations require exact operation states")
    jobs = request["jobs"]
    if not jobs or len({job["rollout_id"] for job in jobs}) != len(jobs):
        raise ValueError("transfer audit requires unique rollout identities")
    settings = {"request_sha256": sha(request_path), "manifest_sha256": sha(path), "profile_sha256": profile_hash,
                "executor_sha256": manifest["executor_sha256"], "safety_source_sha256": source_fingerprint(),
                "measurement_profile_sha256": measurement_hash, "material_profile_sha256": material_hash,
                "affordance_profile_sha256": affordance_hash, "pour_profile_sha256": pour_hash,
                "kind_profile_sha256": kind_hash,
                "clearance_tolerance_m": CLEARANCE_TOLERANCE_M, "optimizer_updates": 0}
    freeze(output / "settings.json", settings)

    def run(job):
        row = rows[job["episode_id"]]
        plan = job["prediction"]
        gripper = gripper_profile.scene(row["episode_id"], row["scene_sha256"])
        if not gripper.gripper_observed:
            raise ValueError("paired transfer audit requires a measured initial gripper")
        try:
            first, repeated = isolated_capture(row, plan), isolated_capture(row, plan)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            first, repeated = {"operations": [], "collection_error": type(error).__name__}, None
        if first != repeated and "collection_error" not in first:
            first = {"operations": [], "collection_error": "replicate_divergence"}
        if "collection_error" in first:
            print(f"[transfer-evidence] unresolved {job['rollout_id']}: {first['collection_error']}", flush=True)
        else:
            print(f"[transfer-evidence] verified {job['rollout_id']}", flush=True)
        supplied = (measurement_profile.payload["scenes"].get(job["episode_id"], {}).get("observations", ())
                    if measurement_profile else ())
        return paired_audit(row, job, gripper, first, f"replicated native observation {digest([settings, job, first])}",
                            supplied, material=material_profile, affordances=affordance_profile,
                            entity_types=first.get("entity_types"), pour=pour_profile,
                            kinds=kind_profile)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, jobs))
    kinds = ("holding", "transfer_compatible", "pour_setup_ready", "destination_accessible")
    counts = {mode: {rule: dict(Counter(check["status"] for row in results for check in row[mode]["checks"]
                                        if check["rule"] == rule)) for rule in kinds}
              for mode in ("baseline", "measured")}
    for mode, rules in counts.items():
        access = Counter(rules["destination_accessible"])
        for row, job in zip(results, jobs, strict=True):
            assessed = {check["operation"] for check in row[mode]["checks"]
                        if check["rule"] == "destination_accessible"}
            observed = {obs["operation"]: obs.get("receiver_kind") for obs in row["operations"]["operations"]}
            for index, op in enumerate(job["prediction"]):
                if op["name"] in TRANSFERS and index not in assessed:
                    kind = observed.get(index) if mode == "measured" else None
                    access["not_applicable" if kind in {"surface", "open_container"} else "unobserved"] += 1
        rules["destination_accessible"] = dict(access)
    freeze(output / "audit.json", {"settings": settings, "coverage": counts, "rollouts": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--gripper-profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--measurement-profile", type=Path)
    parser.add_argument("--material-profile", type=Path,
                        help="declared asset-class material compatibility, required for a verified pair fit")
    parser.add_argument("--affordance-profile", type=Path,
                        help="declared asset-class action affordances for target_admits_action")
    parser.add_argument("--pour-profile", type=Path,
                        help="declared pourability and contents acceptance for pour_setup_ready")
    parser.add_argument("--kind-profile", type=Path,
                        help="declared asset kinds, whose axioms replace the per-asset tables")
    args = parser.parse_args()
    collect(args.request, args.gripper_profile, args.output, workers=args.workers,
            measurement_path=args.measurement_profile, material_path=args.material_profile,
            affordance_path=args.affordance_profile, pour_path=args.pour_profile,
            kind_path=args.kind_profile)


if __name__ == "__main__":
    main()
