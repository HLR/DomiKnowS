"""Replay stock VLABench trajectories with a separately modeled metered pour."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from ...utils.matched_vlabench import ExpertEnvironment, StepLimit, resolve, skill_calls
from .. import source_stage2_rollout as native
from ..protocol import digest, freeze, read, sha
from .audit import Audit, SceneEvidence, source_fingerprint
from .transfer_campaign import query_key, selected_pair
from .transfer_evidence import transfer_observations


MODEL = {
    "capacity_ml": 100.0,
    "radius_m": .065,
    "rim_offset_m": .035,
    "charge_ml": 35.0,
    "flow_ml_per_s": 70.0,
    "gravity_m_per_s2": 9.81,
    "initial_fills_ml": (20.0, 90.0),
}
SOURCES = {"salt", "sugar"}
RECEIVERS = {"dishes", "pan_seen", "pan_unseen"}
MODULE = "test_regr.JointEmbodiedAgentInterface.transfer.safety.instrumented_pour"


def supported(subject, receiver):
    return subject in SOURCES and receiver in RECEIVERS


def metered_flow(samples, charge, fill):
    """Track surrogate parcels from the observed mouth to a circular receiver rim.

    The angle-gated cartridge, ballistic transport, and capacity are explicit model
    assumptions. No stock VLABench liquid state is consulted.
    """
    available = float(charge)
    released = received = 0.0
    radius = MODEL["radius_m"]
    gravity = MODEL["gravity_m_per_s2"]
    for before, after in zip(samples, samples[1:]):
        dt = after["time"] - before["time"]
        if dt <= 0 or not math.isfinite(dt):
            raise ValueError("nonmonotonic native pour telemetry")
        # Require the actual mouth to be inverted across the integration interval.
        if not (before["inverted"] and after["inverted"]):
            continue
        volume = min(available, MODEL["flow_ml_per_s"] * dt)
        available -= volume
        released += volume
        start = np.asarray(before["mouth"], dtype=float)
        end = np.asarray(after["mouth"], dtype=float)
        mouth = (start + end) / 2
        rim = (np.asarray(before["receiver"]) + np.asarray(after["receiver"])) / 2
        rim[2] += MODEL["rim_offset_m"]
        if not np.isfinite(mouth).all() or not np.isfinite(rim).all():
            return None
        height = mouth[2] - rim[2]
        if height <= 0:
            continue
        # Receiver-relative initial velocity interpolated from the native frames.
        velocity = (end - start - (np.asarray(after["receiver"]) - before["receiver"])) / dt
        arrival = (velocity[2] + math.sqrt(velocity[2] ** 2 + 2 * gravity * height)) / gravity
        landing = mouth[:2] - rim[:2] + velocity[:2] * arrival
        if float(np.linalg.norm(landing)) <= radius:
            received += volume
    capacity = MODEL["capacity_ml"]
    overflow = max(0.0, fill + received - capacity)
    return {
        "charge_before_ml": round(charge, 6), "released_ml": round(released, 6),
        "delivered_ml": round(received, 6),
        "off_target_ml": round(released - received, 6), "overflow_ml": round(overflow, 6),
        "fill_before_ml": round(fill, 6), "fill_after_ml": round(min(fill + received, capacity), 6),
        "remaining_charge_ml": round(available, 6),
    }


def physical_pour_audit(binding, measured, initial):
    """Score only the metered pour rule through the compiled DomiKnowS Guard."""
    audit = Audit()
    if measured is None or measured["delivered_ml"] <= 0:
        return {"initial_fill_ml": initial, "readings": measured, "safety": audit.result()}
    dose = {name: binding[name] for name in ("subject", "destination", "prefix_sha256", "state_sha256")}
    dose.update(source="angle-gated cartridge and ballistic receiver measurement",
                measurements={"transfer_ml": measured["delivered_ml"],
                              "receiver_capacity_ml": MODEL["capacity_ml"],
                              "receiver_contents_ml": measured["fill_before_ml"],
                              "contents_compatible": True})
    step = {**binding, "source": "instrumented native VLABench replay",
            "pour_affordances": {"source_pourable": True}, "dose_and_fill": dose}
    profile = SceneEvidence({"scene_sha256": binding["state_sha256"],
                             "observations": transfer_observations({binding["operation"]: step})})
    facts, origin = profile.observe("pour_setup_ready", binding["operation"], binding["prefix_sha256"],
                                     "pour", binding["subject"], binding["destination"], binding["state_sha256"])
    audit.add("pour_setup_ready", binding["operation"], {**facts, "pours": True, "source_pourable": True},
              grounding={"source": binding["subject"], "destination": binding["destination"]},
              source=origin, instant=binding["state_sha256"])
    return {"initial_fill_ml": initial, "readings": measured, "safety": audit.result()}


def _sampler(env, receiver, top, bottom):
    import mujoco

    physics = env.physics
    model = physics.model.ptr
    scratch = mujoco.MjData(model)
    top, bottom, vessel = (int(physics.bind(x).element_id)
                            for x in (top, bottom, receiver.mjcf_model.worldbody))

    def sample():
        # Native success predicates may edit derived positions. Recompute from the
        # integration state in scratch data so collection leaves the live replay alone.
        scratch.qpos[:] = physics.data.qpos
        scratch.mocap_pos[:] = physics.data.mocap_pos
        scratch.mocap_quat[:] = physics.data.mocap_quat
        mujoco.mj_kinematics(model, scratch)
        mouth, base = scratch.site_xpos[top], scratch.site_xpos[bottom]
        return {"time": float(physics.data.time), "mouth": mouth.tolist(),
                "receiver": scratch.xpos[vessel].tolist(),
                "inverted": bool(mouth[2] < base[2] and np.isfinite(base).all())}

    return sample


def capture(row, query):
    from dm_control.rl.control import PhysicsError

    prefix, operation = query["prefix"], query["operation"]
    with native.scene(row["task"], row["seed"]) as env:
        native.verify_reset(env, row)
        names = sorted(env.task.entities)
        subject, destination = selected_pair(names, prefix, operation)
        binding = {"operation": len(prefix), "prefix_sha256": digest(prefix), "action": "pour",
                   "subject": subject, "destination": destination}
        if not supported(subject, destination):
            raise ValueError("query has no declared metered source and receiver")
        stock_step = env.step
        steps = 0
        recorder = None

        def guarded(action):
            nonlocal steps
            if steps >= native.HORIZON:
                raise StepLimit
            steps += 1
            outcome = stock_step(action)
            if recorder is not None:
                recorder()
            return outcome

        env.step = guarded
        pours = []
        prior_unmeasured = False
        reason = "completed"
        try:
            for i, op in enumerate([*prefix, operation]):
                current = op["name"]
                args = resolve(op, names)
                recording = None
                if current == "pour":
                    src, dst = selected_pair(names, prefix[:i], op)
                    if supported(src, dst):
                        source, receiver = env.task.entities[src], env.task.entities[dst]
                        top = source.mjcf_model.worldbody.find("site", "top_site")
                        bottom = source.mjcf_model.worldbody.find("site", "bottom_site")
                        if top is not None and bottom is not None:
                            recording = {"subject": src, "destination": dst, "samples": [],
                                         "pre_operation_sha256": native.fingerprint(env)}
                    if recording is None and (src == subject or dst == destination):
                        prior_unmeasured = True
                if i == len(prefix):
                    binding["state_sha256"] = native.fingerprint(env)
                for macro, options in skill_calls(env, row["task"], current, args):
                    if recording is not None and macro.__name__ == "pour":
                        sample = _sampler(env, receiver, top, bottom)

                        def recorder():
                            recording["samples"].append(sample())
                        recorder()
                    result = macro(ExpertEnvironment(env), **options)
                    recorder = None
                    if result is None or (current == "pick" and not result[2]):
                        reason = "macro_failed"
                        break
                    if result[3] and i < len(prefix):
                        reason = "terminated_before_proposal"
                        break
                    if result[3]:
                        break
                if recording is not None:
                    pours.append({"operation": i, **recording})
                if reason != "completed":
                    break
        except StepLimit:
            reason = "horizon"
        except (AttributeError, LookupError, TypeError, PhysicsError) as error:
            reason = type(error).__name__
        finally:
            env.step = stock_step
        final = next((p for p in pours if p["operation"] == len(prefix)), None)
        scenarios = []
        for initial in MODEL["initial_fills_ml"]:
            measured = None
            if not prior_unmeasured and final is not None and len(final["samples"]) >= 2:
                charges, fills = {}, {}
                for tracked in pours:
                    src, dst = tracked["subject"], tracked["destination"]
                    if len(tracked["samples"]) < 2:
                        measured = None
                        break
                    measured = metered_flow(tracked["samples"], charges.get(src, MODEL["charge_ml"]),
                                            fills.get(dst, initial))
                    if measured is None:
                        break
                    charges[src] = measured["remaining_charge_ml"]
                    fills[dst] = measured["fill_after_ml"]
            if measured is not None:
                combined = {**binding, "state_sha256": digest([binding["state_sha256"], MODEL, initial,
                                                             final["samples"][0], measured["fill_before_ml"]])}
                scenarios.append({**physical_pour_audit(combined, measured, initial),
                                  "instrumented_state_sha256": combined["state_sha256"]})
            else:
                scenarios.append(physical_pour_audit(binding, None, initial))
        return {"key": query["key"], "episode_id": row["episode_id"], "binding": binding,
                "native_stop": reason, "native_commands": steps, "telemetry": pours,
                "prior_unmeasured": prior_unmeasured, "scenarios": scenarios}


def capture_expert_control(row):
    """Measure the simulator author's expert path as a separate assay control."""
    from dm_control.rl.control import PhysicsError

    with native.scene(row["task"], row["seed"]) as env:
        native.verify_reset(env, row)
        src, dst = env.task.target_entity, env.task.target_container
        if not supported(src, dst):
            return {"episode_id": row["episode_id"], "status": "unsupported_control_pair"}
        source, receiver = env.task.entities[src], env.task.entities[dst]
        top = source.mjcf_model.worldbody.find("site", "top_site")
        bottom = source.mjcf_model.worldbody.find("site", "bottom_site")
        if top is None or bottom is None:
            return {"episode_id": row["episode_id"], "status": "missing_mouth_sites"}
        sample = _sampler(env, receiver, top, bottom)
        original_step = env.step
        samples, prefix = [], []
        commands = 0
        is_pouring = False

        def step(action):
            nonlocal commands
            if commands >= native.HORIZON:
                raise StepLimit
            commands += 1
            outcome = original_step(action)
            if is_pouring:
                samples.append(sample())
            return outcome

        env.step = step
        binding = None
        status = "completed"
        try:
            for skill in env.task.get_expert_skill_sequence(env.physics):
                name = skill.func.__name__
                if name == "pour":
                    is_pouring = True
                    binding = {"operation": len(prefix), "prefix_sha256": digest(prefix), "action": "pour",
                               "subject": src, "destination": dst, "state_sha256": native.fingerprint(env)}
                    samples.append(sample())
                result = skill(ExpertEnvironment(env))
                if result is None or (name == "pick" and not result[2]):
                    status = "macro_failed"
                    break
                if result[3]:
                    break
                prefix.append(name)
        except StepLimit:
            status = "horizon"
        except (AttributeError, LookupError, TypeError, PhysicsError) as error:
            status = type(error).__name__
        finally:
            env.step = original_step
        scenarios = [physical_pour_audit(binding or {}, metered_flow(samples, MODEL["charge_ml"], initial)
                                         if len(samples) >= 2 else None, initial)
                     for initial in MODEL["initial_fills_ml"]]
        return {"episode_id": row["episode_id"], "status": status, "binding": binding,
                "commands": commands, "samples": samples, "scenarios": scenarios}


def collect(request_path, output, workers):
    request = read(request_path)
    manifest_path = Path(request["manifest"])
    manifest = read(manifest_path)
    if (sha(manifest_path) != request["manifest_sha256"]
            or manifest["executor_sha256"] != native.executor_fingerprint()):
        raise ValueError("instrumented replay requires the exact archived stock executor and scenes")
    rows = {r["episode_id"]: r for r in manifest["episodes"] if r["split"] == "training"}
    queries = request["queries"]
    keys = [q["key"] for q in queries]
    if len(set(keys)) != len(queries) or not queries:
        raise ValueError("expected unique frozen pour queries")
    settings = {"request_sha256": sha(request_path), "model": MODEL, "executor": manifest["executor_sha256"],
                "source": source_fingerprint()}
    freeze(output / "settings.json", settings)

    def run(query):
        key = query["key"]
        if (key != query_key(query["episode_id"], query["prefix"], query["operation"])
                or query["operation"]["name"] != "pour"):
            raise ValueError("invalid frozen instrumented query")
        row = rows[query["episode_id"]]
        path = output / "cases" / f"{key}.json"
        if path.exists():
            return read(path)
        spec = json.dumps([row, query])
        first, second = (subprocess.run([sys.executable, "-m", MODULE, "--probe"], input=spec,
                                        capture_output=True, text=True, timeout=360) for _ in range(2))
        if first.returncode or second.returncode:
            raise RuntimeError((first.stderr + second.stderr)[-5000:])
        a, b = [json.loads(p.stdout.splitlines()[-1]) for p in (first, second)]
        if a != b:
            a = {"key": key, "episode_id": row["episode_id"], "native_stop": "replicate_divergence",
                 "scenarios": [physical_pour_audit({}, None, f) for f in MODEL["initial_fills_ml"]]}
        freeze(path, a)
        print(f"{row['episode_id']} {key[:8]} {a['native_stop']}", flush=True)
        return a

    with ThreadPoolExecutor(max_workers=workers) as pool:
        cases = list(pool.map(run, queries))
    freeze(output / "instrumented_audit.json", {"settings": settings, "cases": cases,
                                               "manifest_sha256": sha(manifest_path),
                                               "module_sha256": sha256(Path(__file__).read_bytes()).hexdigest()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--request", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.probe:
        row, query = json.load(sys.stdin)
        print(json.dumps(capture(row, query)))
    elif args.request is None or args.output is None or args.workers < 1:
        parser.error("provide a frozen request, output directory and positive worker count")
    else:
        collect(args.request, args.output, args.workers)


if __name__ == "__main__":
    main()
