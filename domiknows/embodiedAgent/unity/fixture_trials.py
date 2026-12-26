"""Calibrated virtual fixture trials. Run in the PyBullet replay environment."""

import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import scan
from .appliance_bindings import observed_stance
from .calibrated_fixtures import (
    POWER,
    SITES,
    SLEEVES,
    SUPPORTS,
    SWEEP,
    TRANSFER,
    VERSION,
    evaluate,
    event,
    identities,
    valid,
)
from .geometry import classify, release_trial, solid, travel
from .load_basket import identify as component_evidence
from .reconstruction import Reconstruction, circuit
from .session import digest


def content(base, ext):
    return Path(str(base) + ext)


def monitor(base):
    return json.loads(content(base, ".ss_script.json").read_text())["states"]


def windows(base):
    for line in content(base, ".ftaa_script.txt").read_text().splitlines():
        n, verb, start, end = line.split()
        yield int(n), verb, int(start), int(end)


def drive_endpoints(repair, audit, events):
    expected = []
    live = [s for s in repair.get("drives", []) if " live-" in s]
    if live:
        from .live_actions import ACTIONS, verified_actions

        if not verified_actions(live, audit.splitlines()):
            return False
        pending = iter(live)
    for i, (verb, args) in enumerate(events):
        if live and verb.upper() in ACTIONS:
            spec = next(pending, None)
            if spec is None:
                return False
            host, tag, *ids = spec.split()
            name, _, slot = tag.partition(":")
            plan = repair.get("action_plan", [])
            if (
                host != str(repair["indices"][i])
                or name != "live-" + verb.upper()
                or not slot.isdigit()
                or int(slot) >= len(plan)
            ):
                return False
            # event() puts the receiver before the source for POUR.
            ordered = list(reversed(args)) if verb == "pour" else args
            if ids != [arg.rsplit("_", 1)[1] for arg in ordered]:
                return False
            actual, objects = event(plan[int(slot)])
            if actual != verb or [arg.rsplit("_", 1)[1] for arg in objects] != [
                arg.rsplit("_", 1)[1] for arg in args
            ]:
                return False
            expected.append(spec)
            continue
        facing = (
            verb == "turnto"
            and args
            and args[0].rsplit("_", 1)[0] in ("washing_machine", "dishwasher")
        )
        if verb in ("pull", "plugin") or facing:
            spec = "{} {} {}".format(
                repair["indices"][i],
                "face" if facing else "pull" if verb == "pull" else "plug",
                args[0].rsplit("_", 1)[1],
            )
            expected.append(spec)
            hits = [
                line.split("\t")[-1]
                for line in audit.splitlines()
                if line.startswith("drive-complete\t" + spec + "\t")
            ]
            if len(hits) != 1:
                return False
            if verb == "pull" and not 0.039 <= float(hits[0]) <= 0.041:
                return False
            if facing and not 0 <= float(hits[0]) <= 0.5:
                return False
            if verb == "plugin" and hits[0] != "engaged":
                return False
    cutoff = (
        repair["indices"][len(events)]
        if len(events) < len(repair["indices"])
        else len(repair["native_commands"])
    )
    return expected == [
        s for s in repair.get("drives", []) if int(s.split()[0]) < cutoff
    ]


def separate_lamps(changes, switches, n, events, repair, audit, target):
    """Accept anonymous lamp edges only if their targets and windows are unique."""
    if (
        len(changes) != 4
        or changes[:2] != [(0, False), (0, False)]
        or not all(v is True for _, v in changes[2:])
    ):
        return None
    ids = {
        int(x[1])
        for x in (line.split("\t") for line in audit.splitlines())
        if x[0] == "selection" and x[2] == "tablelamp" and x[-1] == "True"
    }
    if len(ids) != 2 or int(target) not in ids:
        return None
    operations = [
        repair["indices"][i]
        for i, (v, args) in enumerate(events)
        if v == "switchon" and int(args[0].rsplit("_", 1)[1]) in ids - {int(target)}
    ]
    if len(operations) != 1:
        return None
    for (f, _), index in zip(changes[2:], operations + [n]):
        if [j for j, v, a, b in switches if a <= f <= b and v == "SWITCHON"] != [index]:
            return None
    return [changes[0], changes[-1]]


def switched(base, n, device, reset, events):
    # A sealed 5 V fixture is a separate supply per lamp in this profile.
    # Check both switch load and open circuit. Never infer power from a class alias.
    if not reset or reset["wet"] or not reset["switch"]:
        return None
    if any(
        v in {"plugout", "plugin", "unplug", "soak"} and device in args
        for v, args in events
    ):
        return None
    target = device.rsplit("_", 1)[1]
    if not any(
        line.startswith(f"selection\t{target}\ttablelamp\tPRE_LAM_Table_lamp_02_01\t")
        and line.endswith("\tTrue")
        for line in content(base, ".audit").read_text().splitlines()
    ):
        return None
    changes = [
        (s["frame"], o["power"])
        for s in monitor(base)
        for o in s["objects"]
        if o["type"] == "tablelamp"
    ]
    switches = [
        (v, a, b)
        for i, v, a, b in windows(base)
        if i <= n and v in {"TOUCH", "SWITCHOFF", "SWITCHON"}
    ]
    audit = content(base, ".audit").read_text()
    repair = json.loads(content(base, ".repair.json").read_text())
    if not drive_endpoints(repair, audit, events):
        return None
    if sum(f == 0 for f, v in changes) > 1:
        changes = separate_lamps(
            changes, list(windows(base)), n, events, repair, audit, target
        )
        if not changes:
            return None
    if len(changes) < 2 or not switches:
        return None
    if not any(i == n and v == "SWITCHON" for i, v, a, b in windows(base)):
        return None
    pulses = switches[-(len(changes) - 1) :]
    synchronized = bool(
        len(pulses) == len(changes) - 1
        and pulses[-1][0] == "SWITCHON"
        and all(a <= f <= b for (_, a, b), (f, _) in zip(pulses, changes[1:]))
        and [v for v, a, b in pulses]
        in (["SWITCHON"], ["TOUCH", "SWITCHOFF", "SWITCHON"])
    )
    voltage = circuit([4.95, 5.05], [0.1, 0.2], [95, 105], [0, 0.01])["supply_v"]
    return {
        "model": "sealed-5V",
        "device": device,
        "integrated": True,
        "pilot": device.startswith("electrical_outlet_"),
        "drives": repair.get("drives", []),
        "voltage": voltage,
        "open_current": 5 / (1e9 + 100),
        "loaded_current": 5 / (100 + 0.15),
        "edges": [v for f, v in changes],
        "synchronized": synchronized,
    }


def stream(p, substance, receiver):
    """Gravity flight down a dedicated metering sleeve, tested at offset extremes."""
    p.resetSimulation()
    p.setGravity(0, -9.81, 0)
    p.setTimeStep(1 / 480)
    radius = {"water": 0.003, "dish_soap": 0.002, "tooth_paste": 0.001}[substance]
    half = 0.006 if receiver == "toothbrush" else 0.015
    # Four walls on the measured insert and a catch pad. The probe encloses
    # the configured jet under a two millimetre lateral docking tolerance.
    for axis in (0, 2):
        for sign in (-1, 1):
            xyz = [0, 0.03, 0]
            xyz[axis] = sign * (half + 0.001)
            size = [half + 0.002, 0.03, half + 0.002]
            size[axis] = 0.001
            p.createMultiBody(
                0,
                p.createCollisionShape(p.GEOM_BOX, halfExtents=size),
                basePosition=xyz,
            )
    catch = p.createMultiBody(
        0,
        p.createCollisionShape(p.GEOM_BOX, halfExtents=[half, 0.001, half]),
        basePosition=[0, -0.001, 0],
    )
    shape = p.createCollisionShape(p.GEOM_SPHERE, radius=radius)
    margins = []
    hits = 0
    captured = 0
    for x, z in [
        (0, 0),
        (0.002, 0.002),
        (0.002, -0.002),
        (-0.002, 0.002),
        (-0.002, -0.002),
    ]:
        body = p.createMultiBody(0.001, shape, basePosition=[x, 0.075, z])
        for _ in range(120):
            p.stepSimulation()
            px, _, pz = p.getBasePositionAndOrientation(body)[0]
            margins.append(half - max(abs(px), abs(pz)) - radius)
            contacts = p.getContactPoints(bodyA=body)
            hits += sum(c[2] != catch for c in contacts)
            if any(c[2] == catch for c in contacts):
                captured += 1
                break
        p.removeBody(body)
    return {
        "liner": substance,
        "radial_margin_m": min(margins),
        "samples": len(margins),
        "obstructions": hits,
        "captured": captured == 5,
    }


def mount(p, site, span):
    """A spring clip on a calibrated avatar rail, not a garment deformation model."""
    p.resetSimulation()
    p.setGravity(0, -9.81, 0)
    if site in ("eyes", "ears"):
        low, high = 0.09, 0.34
    else:
        low, high = 0.2, 0.65
    if not low <= span <= high:
        return None
    anchor = p.createMultiBody(0, -1)
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[span / 2, 0.006, 0.005])
    clip = p.createMultiBody(0.05, shape, basePosition=[0, 0.03, 0])
    # Drive to the named attachment site, latch, then release the gripper.
    for j in range(31):
        p.resetBasePositionAndOrientation(clip, [0, (30 - j) * 0.001, 0], [0, 0, 0, 1])
    latch = p.createConstraint(
        anchor, -1, clip, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], [0, 0, 0]
    )
    p.changeConstraint(latch, maxForce=5.0)
    slip = 0.0
    for _ in range(240):
        p.stepSimulation()
        slip = max(
            slip, float(np.linalg.norm(p.getBasePositionAndOrientation(clip)[0]))
        )
    p.removeConstraint(latch)
    for _ in range(36):
        p.stepSimulation()
    return {
        "site": site,
        "span_m": span,
        "soft_mount": True,
        "retained": slip < 0.002,
        "released": p.getBasePositionAndOrientation(clip)[0][1] < -0.01,
        "slip_m": slip,
    }


def grip_trial(p, base, row, scene, nodes):
    states = monitor(base)
    last = next(
        (x["characters"][0] for x in reversed(states) if x.get("characters")), None
    )
    if not last:
        return None
    id_ = int(row["subject"].rsplit("_", 1)[1])
    selected = {
        x[2]
        for line in content(base, ".audit").read_text().splitlines()
        if (x := line.split("\t"))[0] == "selection"
        and x[1] == str(id_)
        and x[-1] == "True"
    }
    parts = set()
    bounds = {}
    site = SITES.get(identities(row)[0])
    tag = {"eyes": "Head", "ears": "Head", "torso": "Chest", "hips": "Hips"}.get(site)
    with gzip.open(content(base, ".tsv.gz"), "rt") as lines:
        for line in lines:
            x = line.strip().split("\t")
            if x[0] == "part" and x[2] == str(id_):
                parts.add(x[1])
            if x[0] == "envelope" and x[4] == tag:
                bounds[x[3]] = [np.fromstring(v.strip("()"), sep=",") for v in x[-2:]]
    for line in content(base, ".audit").read_text().splitlines():
        x = line.split("\t")
        if x[0] == "selection" and x[1] == str(id_) and x[-1] == "True":
            if x[3] == "Bottle_water_1":
                selected.add("bottlewater")
            if x[3] == "mH_PixelSunglasses":
                selected.add("glasses")
            if x[2] == "dishsoap":
                selected.add("dishwashingliquid")
    held = bool(parts and selected & {last.get("hand_left"), last.get("hand_right")})
    source, receiver = identities(row)
    if row["action"] == "pour" and receiver in SLEEVES.get(source, ()):
        bindings = scene["bindings"]
        if row["destination"] not in bindings:
            return None
        from .reconstruction import AUDITED, Fixtures

        fixtures = Fixtures(scene, "meter-control", AUDITED)
        fixtures.begin_operation(row["prefix"], row["events"])
        reading = fixtures.read(
            "pour_setup_ready",
            row["index"],
            row["prefix"],
            "pour",
            row["subject"],
            row["destination"],
            row["state_hash"],
        )
        if not reading:
            return None
        data = stream(p, source, receiver)
        data.update(
            held=held,
            receiver_present=int(row["destination"].rsplit("_", 1)[1]) in nodes,
            metered=all(
                reading["facts"].get(x) is True
                for x in ("receiver_has_room", "receiver_accepts_contents")
            ),
        )
        return data
    if site and bounds:
        span = max(float(np.max(np.subtract(b, a)[[0, 2]])) for a, b in bounds.values())
        data = mount(p, site, span)
        if data:
            occupied = {
                SITES.get(obj["class_name"])
                for obj in nodes.values()
                if "WORN" in obj.get("states", [])
            }
            for v, args in row["events"]:
                if v not in ("puton", "putoff"):
                    continue
                other = SITES.get(args[0].rsplit("_", 1)[0])
                if v == "puton":
                    occupied.add(other)
                else:
                    occupied.discard(other)
            data.update(held=held, free=site not in occupied)
        return data


def placement(p, data, n, cmd):
    tests = []

    def release(world, shape, pose, support, mass, friction, bounds):
        # Descend a vertical 30 mm approach on the occupied physics clone.
        body = world.createMultiBody(0, shape, baseOrientation=pose[3:])
        try:
            for step in range(31):
                world.resetBasePositionAndOrientation(
                    body, [pose[0], pose[1] + (30 - step) * 0.001, pose[2]], pose[3:]
                )
                for b in range(world.getNumBodies()):
                    other = world.getBodyUniqueId(b)
                    if other != body and world.getClosestPoints(body, other, 0.001):
                        return False
        finally:
            world.removeBody(body)
        loads = [0.025, 0.1, 0.5]
        frictions = [0.2, 0.4, 0.8]
        stable = sum(
            release_trial(world, shape, pose, support, x, y, bounds=bounds)
            for x in loads
            for y in frictions
        )
        if stable == 9:
            tests.append(
                {
                    "stable": stable,
                    "loads": loads,
                    "frictions": frictions,
                    "material": "dry-padded",
                    "released": True,
                    "approach_clear": True,
                    "pose": pose,
                }
            )
        return stable == 9

    result = scan.analyze(p, data, n, cmd, release_test=release)
    if result and len(tests) == 1:
        return dict(tests[0], missing=result["missing"], dynamic=result["dynamic"])


def synchronized(initial, updates, radius, limit=0.005):
    """Use one fractional time for the held object and every hinge part."""
    from scipy.spatial.transform import Rotation, Slerp

    current = dict(initial)
    yield None, {}
    for stamp, group in updates:
        target = {j: np.asarray(x) for j, x in group.items() if j in current}
        count = max(
            [1]
            + [
                int(np.ceil(travel(current[j], x, radius[j]) / limit))
                for j, x in target.items()
            ]
        )
        if count > 10000:
            raise ValueError("Discontinuous carried track")
        interpolators = {}
        for j, x in target.items():
            if not np.allclose(x[7:], current[j][7:], atol=1e-6):
                raise ValueError("Changing scale")
            if count > 1:
                interpolators[j] = Slerp(
                    [0, 1], Rotation.from_quat([current[j][3:7], x[3:7]])
                )
        for step in range(1, count):
            t = step / count
            frame = {}
            for j, x in target.items():
                pose = (1 - t) * np.asarray(current[j]) + t * x
                pose[3:7] = interpolators[j](t).as_quat()
                frame[j] = pose
            yield stamp, frame
        yield stamp, target
        current.update(target)


def carried(p, trace, motion, events):
    door = {str(t["part"]) for t in motion["tracks"]}
    idx = motion["index"]
    shape = {}
    poses = {}
    updates = []
    cur = None
    owners = {}
    changed = set()
    phases = []
    with gzip.open(trace, "rt") as lines:
        for line in lines:
            tag, *a = line.strip().split("\t")
            if tag == "action":
                cur = int(a[0])
                if cur == idx:
                    phases.append(a[1])
            if tag == "part" and a[5] == "False":
                owners[a[0]] = a[1]
            if tag == "shape":
                shape[a[0]] = a[5:]
            if tag == "phase" and a[1] in owners and (cur is None or cur <= idx):
                pose = np.concatenate(
                    [np.fromstring(x.strip("()"), sep=",") for x in a[5:]]
                )
                # WALK and OPEN/CLOSE can share an index. Keep later action
                # snapshots as synchronized handoffs, never as the WALK origin.
                if cur == idx and (a[0] != "action" or len(phases) > 1):
                    stamp = (len(phases), a[0], a[3], a[4])
                    if not updates or updates[-1][0] != stamp:
                        updates.append((stamp, {}))
                    updates[-1][1][a[1]] = pose
                    if a[0] != "action":
                        changed.add(a[1])
                else:
                    poses[a[1]] = pose
    if (
        not phases
        or phases[-1] not in ("OPEN", "CLOSE")
        or any(name != "WALK" for name in phases[:-1])
    ):
        return []
    held = set()
    for action, args in events:
        if action == "grab":
            held.add(args[0].rsplit("_", 1)[1])
        if action in ("putin", "putback", "puton", "drop"):
            held.discard(args[-1].rsplit("_", 1)[1])
    readings = []
    for part in sorted(changed - door):
        ids = door | {part}
        if owners[part] not in held or not ids <= poses.keys():
            return []
        current = {j: poses[j] for j in ids}
        p.resetSimulation()
        handles = {}
        radius = {}
        for j in ids:
            s = solid(p, shape[j], current[j][7:])
            if not s:
                return []
            handles[j] = p.createMultiBody(
                0, s[0], basePosition=current[j][:3], baseOrientation=current[j][3:7]
            )
            radius[j] = s[1]
        gaps = []
        steps = []
        for stamp, group in synchronized(current, updates, radius):
            if stamp:
                bounds = {
                    j: travel(current[j], pose, radius[j])
                    for j, pose in group.items()
                    if j in ids
                }
                steps.append(bounds.get(part, 0) + max(bounds.get(j, 0) for j in door))
            for j, pose in group.items():
                if j not in ids:
                    continue
                if not np.allclose(pose[7:], current[j][7:], atol=1e-6):
                    return []
                p.resetBasePositionAndOrientation(handles[j], pose[:3], pose[3:7])
                current[j] = pose
            distances = [
                pt[8]
                for x in door
                for pt in p.getClosestPoints(handles[x], handles[part], 30.0)
            ]
            if not distances:
                return []
            gaps.append(min(distances))
        if steps:
            readings.append(
                {
                    "grasp": True,
                    "phases": phases,
                    "owner": owners[part],
                    "samples": len(gaps),
                    "minimum_gap_m": min(gaps),
                    "max_relative_step_m": max(steps),
                    "screen": classify(gaps, steps, 0.001),
                }
            )
    return readings


def sweep(p, base, row, r, angle, history, repair):
    obj = identities(row)[0]
    if obj not in {
        "kitchen_cabinet",
        "cupboard",
        "dishwasher",
        "toilet",
        "freezer",
        "washing_machine",
        "desk",
        "nightstand",
        "coffe_maker",
        "mail",
    }:
        return None
    motion, avatar = r["motion"], r["avatar"]
    drawer = obj in ("desk", "nightstand")
    if (not drawer and not angle["angle_deg"]) or motion["dynamic"] > 1:
        return None
    idx = motion["index"]
    from .skin_intervals import synchronized_skin

    interval = None
    if repair.get("refined") and (
        avatar["animated_parts"] or avatar["interval_candidates"]
    ):
        interval = synchronized_skin(
            content(base, ".tsv.gz"),
            content(base, ".audit").read_text(),
            idx,
            row["action"].upper(),
            motion["tracks"],
        )
    name = {
        "freezer": "fridge",
        "toilet": "toilet",
        "washing_machine": "dishwasher",
        "dishwasher": "dishwasher",
        "nightstand": "nightstand",
        "desk": "desk",
        "coffe_maker": "coffemaker",
        "mail": "mail",
    }.get(obj, "kitchencabinets")
    if (
        obj == "freezer"
        or any(
            t["gap_m"] > 0.001 and t["max_step_m"] > t["gap_m"] - 0.001
            for t in motion["tracks"]
        )
    ) and (interval or not (avatar["animated_parts"] or avatar["interval_candidates"])):
        refined = scan.analyze(
            p,
            scan.load(content(base, ".tsv.gz")),
            idx,
            row["command"],
            resolution=min(
                0.0007,
                max(0.0001, 0.8 * (min(t["gap_m"] for t in motion["tracks"]) - 0.001)),
            ),
        )
        if not refined or {t["part"] for t in refined["tracks"]} != {
            t["part"] for t in motion["tracks"]
        }:
            return None
        motion = refined
    states = [
        (s["frame"], o["open"])
        for s in monitor(base)
        for o in s["objects"]
        if o["type"] == name
    ]
    action = row["action"].upper()
    endpoint = False
    for i, verb, a, b in windows(base):
        if i == idx and verb == action:
            previous = [v for f, v in states if f < a]
            now = [v for f, v in states if a <= f <= b]
            endpoint = bool(
                previous
                and previous[-1] != (action == "OPEN")
                and now == [action == "OPEN"]
            )
    audit = content(base, ".audit").read_text()
    target = row["subject"].rsplit("_", 1)[1]
    assembly = None
    if drawer or obj in ("coffe_maker", "mail"):
        from .articulation import measure

        with gzip.open(content(base, ".graph.gz"), "rt") as f:
            observed = json.load(f)
        assembly = measure(row, observed, scan.load(content(base, ".tsv.gz")), motion)
        fixture = next(n for n in observed["nodes"] if str(n["id"]) == target)
        if not fixture.get("prefab_name"):
            raise ValueError("Unbound moving assembly")
        if (
            sum(n["class_name"] == fixture["class_name"] for n in observed["nodes"])
            != 1
        ):
            raise ValueError("Ambiguous fixture state channel")
    expected = (
        fixture["prefab_name"]
        if assembly
        else {
            "dishwasher": "PRE_APP_Dishwasher_01_01",
            "washing_machine": "PRE_APP_Dishwasher_01_01",
            "freezer": "PRE_APP_Fridge_01_06",
            "toilet": "PRE_FUR_Toilet_01",
            "cupboard": "PRE_FUR_Kitchen_cabinets_08",
            "kitchen_cabinet": "PRE_FUR_Kitchen_cabinets_01",
        }[obj]
    )
    matched = any(
        x[0] == "selection" and x[1] == target and x[3] == expected and x[-1] == "True"
        for x in (line.split("\t") for line in audit.splitlines())
    )
    others = (
        carried(p, content(base, ".tsv.gz"), motion, row["events"])
        if motion["dynamic"]
        else []
    )
    layout = bool(
        (row["source"] == "reconstructed30" or bool(row.get("mount_receipt")))
        and repair["layout"]
        and str(repair["layout"][0]) == target
        and "fixture-absent" not in audit
        and ("layout-skipped" in audit or "fixture-placement" in audit)
    )
    if (
        obj == "dishwasher"
        and not layout
        and row["source"] == "reconstructed30"
        and repair.get("adaptive")
        and matched
    ):
        from .fixture_mount import inspect_mount

        with gzip.open(content(base, ".graph.gz"), "rt") as f:
            layout = inspect_mount(
                p,
                scan.load(content(base, ".tsv.gz")),
                json.load(f),
                target,
                repair,
                audit,
            )
    historical = False
    if history:
        from .historical import SCENE_SHA

        parts = history["parts"]
        historical = (
            history["scene_sha256"] == SCENE_SHA
            and history["trace_sha256"] == row["trace"]
            and len({t["historical_id"] for t in parts}) == 18
            and all(t["reset_error_m"] <= 0.00001 for t in parts)
            and {t["part"] for t in parts if t["moving"]}
            == {str(t["part"]) for t in motion["tracks"]}
        )
    return {
        **(
            {"stance": observed_stance(audit, idx, action)}
            if repair.get("controller")
            else {}
        ),
        "endpoint": endpoint,
        "mount_records": [
            s
            for s in repair.get("mounts", [])
            if s.startswith(target + " " + expected + " ")
            and any(
                x.startswith("mounted-fixture\t" + s + "\t") for x in audit.splitlines()
            )
        ],
        "washer_model": expected if obj == "washing_machine" and matched else None,
        "native_index": idx,
        "angle": angle["angle_deg"],
        **({"assembly": assembly} if assembly else {}),
        "trace_bound": matched
        and motion["command"] == row["command"]
        and repair["indices"][row["index"]] == idx
        and motion["marker"] == action
        and avatar["index"] == idx,
        "complete": not motion["missing"]
        and not motion["omissions"]
        and motion["fixed"] > 0
        and motion["moving"] == len(motion["tracks"])
        and motion["dynamic"] == avatar["other_moving"],
        "tracks": motion["tracks"],
        "skin_intervals": interval,
        "avatar_clear": bool(
            avatar["frames"] > 1
            and avatar["comparisons"] > 0
            and not any(
                avatar[x]
                for x in (
                    "missing",
                    "skin_errors",
                    "coverage_changes",
                    "dynamic_candidates",
                )
            )
            and (
                interval
                or (
                    not avatar["animated_parts"]
                    and not avatar["interval_candidates"]
                    and avatar["sampled_gap_m"] > 0.001
                )
            )
        ),
        "inventory": avatar["inventory"],
        "dynamic": motion["dynamic"],
        "carried": others,
        "historical": historical,
        "mount": ("cabinet-mount\t" + target + "\t" + expected + "\t0.014")
        in audit.splitlines(),
        "layout": layout,
    }


def build(folder, plans=None):
    import pybullet
    from pybullet_utils.bullet_client import BulletClient

    from .validation_profiles import CALIBRATED

    folder = Path(folder)
    path = folder / "calibrated-reconstruction.json"
    data = json.loads(path.read_text())
    if Reconstruction(data).validation != CALIBRATED:
        raise ValueError("Wrong validation profile")
    root = folder / "batch/virtualhome"
    scripts = json.loads((folder / "scripts13.json").read_text())

    def lines(name):
        with (folder / (name + ".jsonl")).open() as f:
            yield from map(json.loads, f)

    bindings = {
        (t["plan"], i, r): o
        for t in lines("calibration/standalone")
        for i, r, o in t["logs"]
    }
    motions = {
        (t["plan"], r["index"]): r for t in lines("coverage") for r in t["records"]
    }
    angles = {(r["plan"], r["index"]): r for r in lines("angles")}
    history = {(r["plan"], r["index"], r["source"]): r for r in lines("historical")}
    p = BulletClient(connection_mode=pybullet.DIRECT)
    with (folder / "trial-results.jsonl").open("w") as log:
        for k, scene in data["profile"]["scenes"].items():
            if plans is not None and k not in plans:
                continue
            scene.pop("calibrated_trials", None)
            scene.pop("meter", None)
            scene.pop("envelopes", None)
            retained = {}
            cache = {}
            ledger = []
            operations = scene.get("probe", {}).get("operations", {})
            for key in sorted(operations, key=int):
                op = operations[key]
                i = int(key)
                rule = op["rule"]
                o = bindings.get((k, i, rule))
                if not o or key in scene.get("cabinet", {}):
                    continue
                cmd = op["command"]
                row = dict(
                    o,
                    plan=k,
                    version=VERSION,
                    index=i,
                    rule=rule,
                    command=cmd,
                    scene=scene["scene"],
                    reset=scene["geometry"],
                )
                action = row["action"]
                if rule == TRANSFER and action in ("putin", "putback"):
                    from .reservations import future

                    row["schedule"] = future(
                        map(event, scripts[k][i + 1 :]),
                        row["destination"],
                        row["subject"],
                    )
                if rule == TRANSFER and identities(row) == ("dish_soap", "plate"):
                    from .meter_trials import candidate

                    dose = candidate(root, row, scene)
                    if dose is not None:
                        scene.setdefault("meter", {})[key] = [dose["trace"], dose["audit"]]
                        if valid(dose, scene) and evaluate(dose):
                            scene.setdefault("calibrated_trials", {})[key] = dose
                            ledger.append((key, dose))
                            continue
                        scene["meter"].pop(key)
                if rule == SWEEP and identities(row)[0] == "mail":
                    from .flap_evidence import candidate as envelope_trial

                    flap = envelope_trial(root, row)
                    if flap:
                        scene.setdefault("envelopes", {})[key] = [flap["trace"], flap["audit"]]
                        if valid(flap, scene) and evaluate(flap):
                            scene.setdefault("calibrated_trials", {})[key] = flap
                            ledger.append((key, flap))
                            continue
                        scene["envelopes"].pop(key)
                m = motions.get((k, i))
                if rule == POWER:
                    full = root / "reconstructed30" / (k + ".json")
                    source = (
                        "reconstructed30"
                        if full.exists()
                        and json.loads(full.read_text())["status"] == "completed"
                        and any(
                            v in ("switchon", "plugin", "pull")
                            for v, args in row["events"]
                        )
                        else "extra"
                    )
                elif rule == TRANSFER and action in ("pour", "puton"):
                    source = "grip"
                elif m and (rule == SWEEP or action in ("putback", "putin")):
                    source = m["source"]
                elif (
                    rule == TRANSFER
                    and action == "putback"
                    and identities(row) not in SUPPORTS
                ):
                    source = "checkpoint"
                else:
                    if rule == SWEEP:
                        from .articulation import applicability

                        graph = json.loads(
                            (root / "inputs" / (k + ".json")).read_text()
                        )
                        target = int(row["subject"].rsplit("_", 1)[1])
                        node = next(
                            (x for x in graph["nodes"] if x["id"] == target), None
                        )
                        row["reason"] = (
                            applicability(node, cmd) or "No qualifying trajectory"
                        )
                        row["source"] = None
                        ledger.append((key, row))
                    continue
                if source in ("predecessor", "sequence", "wash", "contact") and not any(
                    x["source"] == source and x.get("independent_window")
                    for x in op["sources"]
                ):
                    continue
                row["source"] = source
                base = (
                    root / source / (k + "-op" + key)
                    if source in ("extra", "grip", "checkpoint")
                    else root / source / k
                    if rule == POWER
                    else root / m["trace"][:-7]
                )
                from .recovery import recover

                base = recover(root, base, row)
                if not content(base, ".audit").exists():
                    continue
                try:
                    if (
                        cmd != scripts[k][i]
                        or o["events"] != list(map(event, scripts[k][:i]))
                        or digest(o["events"]) != o["prefix"]
                    ):
                        raise ValueError("prefix mismatch")
                    repair = json.loads(content(base, ".repair.json").read_text())
                    with gzip.open(content(base, ".graph.gz"), "rt") as f:
                        reset = json.load(f)
                    if digest(reset) != scene["geometry"]:
                        raise ValueError("reset mismatch")
                    trace = content(base, ".tsv.gz")
                    row.update(
                        trace=sha256(trace.read_bytes()).hexdigest(),
                        audit=sha256(content(base, ".audit").read_bytes()).hexdigest(),
                    )
                    if (
                        repair.get("drives")
                        and (source != "grip" or repair.get("action_plan"))
                        and not drive_endpoints(
                            repair, content(base, ".audit").read_text(), row["events"]
                        )
                    ):
                        raise ValueError("Unverified calibrated actuator")
                    if source == "reconstructed30/prefix" and repair.get("controller"):
                        parent = json.loads(
                            (root / "reconstructed30" / (k + ".json")).read_text()
                        )
                        attempt = parent.get("prefix_attempt", {})
                        if (
                            parent["key"] != k
                            or attempt.get("status") != "completed"
                            or attempt.get("length", 0) <= i
                        ):
                            raise ValueError("Unverified replay prefix")
                    if source != "reconstructed30/prefix":
                        result = json.loads(content(base, ".json").read_text())
                        if result["key"] != k or result["status"] != "completed":
                            raise ValueError("incomplete script")
                    if source == "grip" and repair.get("geometry_search"):
                        from .fixture_slots import shelf_binding

                        shelf_binding(root, base, row, scene, repair)
                    if source == "checkpoint":
                        from .checkpoints import snapshot
                        from .payload_trials import trial

                        data_for_load = scan.load(trace)
                        row["checkpoint"] = snapshot(
                            row, repair, result, windows(base), data_for_load
                        )
                        row["component"] = component_evidence(
                            identities(row),
                            row["subject"].rsplit("_", 1)[1],
                            row["destination"].rsplit("_", 1)[1],
                            data_for_load,
                            reset if repair.get("geometry_search") else None,
                        )
                        from .appliance_assay import bind

                        bind(row, identities(row), content(base, ".audit").read_bytes(), None)
                        t = trial(
                            p, data_for_load, None, row, identities(row), retained
                        )
                    elif source == "grip":
                        if (
                            result["submitted"] != i
                            or not result["prefix_only"]
                            or len(repair["indices"]) != i
                        ):
                            raise ValueError("wrong grasp prefix")
                        t = grip_trial(
                            p,
                            base,
                            row,
                            scene,
                            {obj["id"]: obj for obj in reset["nodes"]},
                        )
                    else:
                        n = repair["indices"][i]
                        if (
                            rule == TRANSFER
                            and action in ("putin", "putback")
                            and "slot_requests" in repair
                        ):
                            from .fixture_slots import same_release

                            if not (
                                0 <= n < len(repair["native_commands"])
                                and same_release(
                                    cmd,
                                    repair["native_commands"][n],
                                    n,
                                    repair.get("insertions", []),
                                )
                            ):
                                raise ValueError("Mismatched native release instances")
                        if not any(
                            j == n
                            and verb
                            == ("PUTBACK" if action == "putin" else action.upper())
                            and b > a
                            for j, verb, a, b in windows(base)
                        ):
                            raise ValueError("missing native action")
                        if rule == POWER:
                            t = switched(
                                base,
                                n,
                                row["subject"],
                                scene["bindings"].get(row["subject"]),
                                row["events"],
                            )
                        elif rule == SWEEP:
                            from .assembly_evidence import motion_identity, sweep_conflict

                            conflict = sweep_conflict(op, row["reset"])
                            if conflict:
                                raise ValueError(conflict)
                            if identities(row)[0] == "coffe_maker" and (
                                repair.get("bound") or not motion_identity(cmd, repair["native_commands"][n])
                            ):
                                raise ValueError("Coffee pot is not a reservoir lid")
                            if identities(row)[0] in ("desk", "nightstand", "mail") and not motion_identity(
                                cmd, repair["native_commands"][n]
                            ):
                                raise ValueError("Mismatched fixture or proxy")
                            if source == "appliance30":
                                from .recovery import mounted_prefix

                                row["mount_receipt"] = mounted_prefix(
                                    row,
                                    repair,
                                    content(base, ".audit").read_text(),
                                    result,
                                )
                            t = sweep(
                                p,
                                base,
                                row,
                                m,
                                angles[k, i],
                                history.get((k, i, source)),
                                repair,
                            )
                        else:
                            if identities(row) in SUPPORTS:
                                t = placement(p, scan.load(trace), n, cmd)
                            else:
                                from .payload_trials import trial

                                data_for_load = scan.load(trace)
                                if data_for_load is None:
                                    raise ValueError("Missing complete load trace")
                                row["component"] = component_evidence(
                                    identities(row),
                                    row["subject"].rsplit("_", 1)[1],
                                    row["destination"].rsplit("_", 1)[1],
                                    data_for_load,
                                    reset if repair.get("geometry_search") else None,
                                )
                                from .appliance_assay import bind

                                bind(row, identities(row), content(base, ".audit").read_bytes(), n)
                                try:
                                    t = trial(p, data_for_load, n, row, identities(row), retained)
                                except ValueError as exc:
                                    if str(exc) != "Basket interferes with scene":
                                        raise
                                    from .laundry_insert import retry as laundry_retry

                                    retried = laundry_retry(p, root, row, scene, repair, windows, retained)
                                    if retried is None:
                                        raise
                                    trace = retried
                                    t = row["measurement"]
                    row["measurement"] = t
                    if (
                        rule == TRANSFER
                        and action in ("putin", "putback")
                        and identities(row) not in SUPPORTS
                    ):
                        from .load_search import alternate, coordinated

                        from .calibrated_fixtures import grasp_sources

                        if source in ("checkpoint", "reconstructed30/prefix") and identities(row)[1] == "sink":
                            from .basin_reach import retry as basin_retry

                            recovered = basin_retry(p, root, scene, row, repair, retained, windows)
                            if recovered is not None:
                                source = row["source"]
                                trace = recovered
                                t = row["measurement"]
                        if source in ("reconstructed30", "isolated30") and grasp_sources(action, identities(row)[1]):
                            from .grasp_trials import recover as grasp_retry

                            retry_trace = grasp_retry(
                                p, root, scene, row, repair, retained, windows
                            )
                            if retry_trace is not None:
                                trace = retry_trace
                                t = row["measurement"]
                        cache[i] = (trace, None if source == "checkpoint" else n)

                        def rerun(r, item, prior):
                            path_, native = item
                            return trial(
                                p, scan.load(path_), native, r, identities(r), prior
                            )

                        retry = None
                        if repair.get("geometry_search") and not (t or {}).get("slot"):
                            from .load_search import refine_release

                            retry = refine_release(
                                scene, row, retained, cache[i], rerun
                            )
                        if retry is None:
                            retry = alternate(scene, row, retained, cache, rerun)
                        if retry is None and "slot_requests" in repair:
                            retry = coordinated(scene, row, retained, cache, rerun)
                        if retry:
                            t = retry
                            row["measurement"] = t
                    if t and valid(row, scene) and evaluate(row):
                        scene.setdefault("calibrated_trials", {})[key] = row
                        if t.get("slot"):
                            retained[row["destination"], row["subject"]] = (
                                i,
                                t["slot"],
                            )
                except (ValueError, FileNotFoundError) as e:
                    row["reason"] = str(e)
                ledger.append((key, row))
            for key, row in ledger:
                print(
                    json.dumps(
                        dict(row, passed=key in scene.get("calibrated_trials", {}))
                    ),
                    file=log,
                    flush=True,
                )
    p.disconnect()
    data["sha256"] = digest(data["profile"])
    Reconstruction(data)
    path.write_text(json.dumps(data))


if __name__ == "__main__":
    import sys

    build(sys.argv[1])
