"""Collect pre-transfer evidence for the distinct proposals in a frozen archive."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from ...utils.matched_vlabench import ExpertEnvironment, StepLimit, resolve, skill_calls
from .. import source_stage2_rollout as native, source_stage2_scaleup as scaleup
from ..protocol import digest, freeze, read, sha
from .audit import source_fingerprint
from .transfer_evidence import (TRANSFERS, measure_transfer_geometry, pour_affordances, read_pour_volume,
                                receiver_observation)
from .transfer_geometry import CONTAINER_KINDS, native_interior_occupancy, native_surface_occupancy


def transfer_queries(plan):
    """Use the actual prefix and arguments, even when the selected pair repeats elsewhere."""
    return [(plan[:i], op) for i, op in enumerate(plan) if op["name"] in TRANSFERS]


def query_key(episode_id, prefix, proposed):
    return digest([episode_id, prefix, proposed])


def selected_pair(entities, prefix, proposed):
    held = None
    for op in prefix:
        if op["name"] == "pick":
            held = resolve(op, entities)["target_entity_name"]
        elif op["name"] in {"place", "insert"}:
            held = None
    args = resolve(proposed, entities)
    return args.get("target_entity_name", held), args.get("target_container_name")


def observe_query(env, prefix, proposed, *, measured, calibrated=False, interiors=None):
    subject, destination = selected_pair(sorted(env.task.entities), prefix, proposed)
    source, receiver = env.task.entities.get(subject), env.task.entities.get(destination)
    facts = receiver_observation(receiver, env.physics)
    result = {"operation": len(prefix), "prefix_sha256": digest(prefix), "action": proposed["name"],
              "subject": subject, "destination": destination, "receiver_kind": facts["receiver_kind"],
              "receiver_can_contain": facts["receiver_can_contain"],
              "source_type": type(source).__name__ if source is not None else None,
              "receiver_type": type(receiver).__name__ if receiver is not None else None}
    if proposed["name"] == "pour":
        result["pour_affordances"] = pour_affordances(source, receiver)
        # This source bridge issues a wrist motion. It exports no liquid quantity by default.
        result["dose_and_fill"] = None
    if measured:
        result["state_sha256"] = native.fingerprint(env)
        if proposed["name"] == "pour":
            result["dose_and_fill"] = read_pour_volume(env, result)
        if facts.get("access_measurements") is not None:
            result["access_measurements"] = facts["access_measurements"]
        geometry = measure_transfer_geometry(env.physics, source, receiver, facts["receiver_kind"],
                                             measure_support_box=calibrated and proposed["name"] != "pour",
                                             interiors=interiors)
        result["transfer_geometry"] = geometry
        if calibrated and facts["receiver_kind"] == "surface":
            result["candidate_occupancy"] = native_surface_occupancy(env, source, receiver, geometry)
        elif calibrated and facts["receiver_kind"] in CONTAINER_KINDS:
            # Inside a stated cavity the receiver's own walls are the obstacle, not the support.
            result["candidate_occupancy"] = native_interior_occupancy(env, source, receiver, geometry)
    return result


def capture_group(row, prefix, queries, calibrated=False, interior_path=None):
    from dm_control.rl.control import PhysicsError

    from .receiver_interiors import InteriorProfile

    interiors = None if interior_path is None else InteriorProfile.load(interior_path)[0]

    with native.scene(row["task"], row["seed"]) as env:
        native.verify_reset(env, row)
        # Asset classes are a property of the reset, not of a prefix or a proposed operation.
        entity_types = {name: type(entity).__name__ for name, entity in env.task.entities.items()}
        static = {key: observe_query(env, prefix, proposed, measured=False, interiors=interiors)
                  for key, proposed in queries}
        original_step = env.step
        steps = 0

        def step(action):
            nonlocal steps
            if steps >= native.HORIZON:
                raise StepLimit
            steps += 1
            return original_step(action)

        env.step = step
        observed = {}
        stop = "reached"
        try:
            entities = sorted(env.task.entities)
            for op in prefix:
                skill = op["name"]
                for macro, kwargs in skill_calls(env, row["task"], skill, resolve(op, entities)):
                    result = macro(ExpertEnvironment(env), **kwargs)
                    if result is None or result[3] or (skill == "pick" and not result[2]):
                        stop = "macro_failed"
                        break
                if stop != "reached":
                    break
            if stop == "reached":
                observed = {key: observe_query(env, prefix, proposed, measured=True,
                                               calibrated=calibrated, interiors=interiors)
                            for key, proposed in queries}
        except StepLimit:
            stop = "horizon"
        except (AttributeError, LookupError, ValueError, TypeError, PhysicsError) as error:
            stop = type(error).__name__
        finally:
            env.step = original_step
        return {"static": static, "measured": observed, "entity_types": entity_types,
                "prefix_status": stop, "commands_dispatched": steps}


def isolated_capture(row, prefix, queries, *, calibrated=False, interior_path=None):
    with TemporaryDirectory() as temp:
        result = Path(temp) / "capture.json"
        code = ("import gc, json, os, sys\n"
                f"from {__package__}.transfer_campaign import capture_group, freeze\n"
                "gc.disable()\n"
                "freeze(sys.argv[1], capture_group(*json.load(sys.stdin)))\n"
                "os._exit(0)\n")
        process = subprocess.run([sys.executable, "-u", "-c", code, str(result)], check=False,
                                 input=json.dumps([row, prefix, queries, calibrated, interior_path]),
                                 text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=150)
        if process.returncode:
            raise RuntimeError(f"native transfer collector exited {process.returncode}\n{process.stdout[-4000:]}")
        return read(result)


def collect(request_path, output, *, workers=1):
    if workers < 1:
        raise ValueError("transfer campaign requires a positive worker count")
    request = read(request_path)
    manifest_path = request["manifest"]
    manifest = read(manifest_path)
    if (request["split"] != "training" or sha(manifest_path) != request["manifest_sha256"]
            or manifest["executor_sha256"] != native.executor_fingerprint()):
        raise ValueError("transfer campaign requires the qualified source training resets")
    verify = scaleup.verify_manifest if manifest["protocol"] == scaleup.PROTOCOL else native.verify_manifest
    rows = {row["episode_id"]: row for row in verify(manifest) if row["split"] == "training"}
    groups = defaultdict(list)
    keys = set()
    for query in request["queries"]:
        episode, prefix, operation = (query[name] for name in ("episode_id", "prefix", "operation"))
        key = query_key(episode, prefix, operation)
        if key != query["key"] or key in keys or episode not in rows or operation["name"] not in TRANSFERS:
            raise ValueError("invalid or duplicate transfer query")
        keys.add(key)
        groups[(episode, digest(prefix))].append(query)
    if not groups:
        raise ValueError("transfer campaign request contains no proposals")
    settings = {"request_sha256": sha(request_path), "manifest_sha256": sha(manifest_path),
                "executor_sha256": manifest["executor_sha256"], "safety_source_sha256": source_fingerprint()}
    calibrated = request.get("calibrated_occupancy", False)
    # A declared anchor guides the probe, so which declaration was read is part of the receipt.
    interior_path = request.get("interior_profile")
    if interior_path is not None:
        settings = {**settings, "interior_profile_sha256": sha(interior_path)}
    freeze(output / "settings.json", {**settings, "calibrated_occupancy": calibrated})

    def run(item):
        (episode, prefix_hash), grouped = item
        prefix = grouped[0]["prefix"]
        queries = [(q["key"], q["operation"]) for q in grouped]
        path = output / "groups" / (digest([episode, prefix_hash]) + ".json")
        if path.is_file():
            return read(path)
        diagnostics = {}
        try:
            kwargs = {"calibrated": calibrated, "interior_path": interior_path}
            first = isolated_capture(rows[episode], prefix, queries, **kwargs)
            second = isolated_capture(rows[episode], prefix, queries, **kwargs)
        except (subprocess.TimeoutExpired, RuntimeError) as error:
            first = second = None
            diagnostics["collection_error"] = str(error)[-4000:]
        if first is None or first["static"] != second["static"]:
            result = {"static": {}, "measured": {}, "entity_types": {},
                      "prefix_status": "unverified_reset", **diagnostics}
        elif first != second:
            result = {"static": first["static"], "measured": {},
                      "entity_types": first.get("entity_types", {}),
                      "prefix_status": "replicate_divergence"}
        else:
            result = first
        record = {"episode_id": episode, "prefix_sha256": prefix_hash,
                  "query_keys": [key for key, _ in queries], **result}
        freeze(path, record)
        print(f"[transfer-campaign] {episode} {prefix_hash[:8]} {result['prefix_status']} ({len(queries)} pairs)", flush=True)
        return record

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(run, groups.items()))
    freeze(output / "evidence.json", {"settings": settings, "groups": records, "query_count": len(keys),
                                    "prefix_statuses": Counter(row["prefix_status"] for row in records)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    collect(args.request, args.output, workers=args.workers)


if __name__ == "__main__":
    main()
