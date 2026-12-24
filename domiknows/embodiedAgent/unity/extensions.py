"""Strict handoff from the legacy script interpreter to external motion controllers."""
import re

EXTENSIONS = frozenset("DROP LIE PLUGIN POUR PULL PUSH PUTOFF PUTON READ RINSE SCRUB SLEEP SQUEEZE TYPE WASH WIPE".split())


def split_script(script):
    for index, line in enumerate(script):
        verb = re.match(r"^\[([A-Za-z_]+)\]", line)
        if not verb:
            raise ValueError("Malformed VirtualHome action")
        name = verb[1].upper()
        if name in EXTENSIONS:
            return script[:index], dict(operation=index, verb=name, line=line,
                                        ids=[int(x) for x in re.findall(r"\((?:\d+\.)?(\d+)\)", line)])
    raise ValueError("Unrecognized legacy parser failure")


def execute_extension(runtime, blocked, *, limit):
    """Run on a disposable synchronized player. Never skip or alias a verb."""
    _, expected = split_script([blocked["line"]])
    arity = {"SLEEP": 0, "POUR": 2}.get(expected["verb"], 1)
    if (expected != dict(blocked, operation=0) or len(blocked["ids"]) != arity
            or len(set(blocked["ids"])) != arity
            or type(blocked["operation"]) is not int or blocked["operation"] < 0
            or type(limit) is not int or limit <= 0):
        raise ValueError("Invalid extension request")
    handler = runtime.controllers.get(blocked["verb"])
    if handler is None:
        return None
    with runtime.clone_at(blocked["operation"]) as clone:
        targets = tuple(clone.resolve(i) for i in blocked["ids"])
        if any(t is None for t in targets) or handler.ready(clone, targets) is not True:
            return None
        frames = []
        for tick in range(limit):
            handler.command(clone, targets, tick)
            frame = clone.physics_step()
            if frame is None or frame["tick"] != tick + 1 or frame.get("teleported") is not False:
                raise ValueError("Invalid extension trajectory")
            frames.append(frame)
            if handler.finished(clone, targets) is True:
                return dict(diagnostic_only=True, action=blocked, frames=frames)
    return None

def resume(runtime, script, cursor, checkpoint, *, limit=600):
    """Continue on a disposable synchronized clone, atomically per action.

    State includes the complete physical snapshot, not just the graph.
    A failed transition never advances the caller's checkpoint.
    """
    from copy import deepcopy
    from hashlib import sha256
    import json
    import math

    def digest(value):
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return sha256(raw.encode()).hexdigest()

    def snapshot(clone):
        state = deepcopy(clone.checkpoint())
        required = ("installation", "scene", "graph", "poses", "joints", "held",
                    "contacts", "fluids_ml", "circuits", "cursor", "prefix")
        if not all(k in state and state[k] is not None for k in required):
            raise ValueError("Incomplete physical checkpoint")
        if not all(state[k] for k in ("installation", "scene", "graph", "poses")):
            raise ValueError("Missing Unity bindings")
        digest(state)
        return state

    if type(cursor) is not int or not 0 <= cursor < len(script) or type(limit) is not int or not 1 <= limit <= 10000:
        raise ValueError("Invalid handoff range")
    if checkpoint.get("cursor") != cursor or checkpoint.get("prefix") != digest(script[:cursor]):
        raise ValueError("Stale script checkpoint")
    with runtime.clone_at(cursor) as clone:
        if clone.disposable is not True or snapshot(clone) != checkpoint:
            raise ValueError("Cannot reproduce physical prefix")
        for index in range(cursor, len(script)):
            line = script[index]
            parsed = re.fullmatch(r"\[(\w+)\]((?:\s+<[^>]+>\s*\((?:\d+\.)?\d+\))*)\s*", line)
            if not parsed:
                raise ValueError("Invalid script syntax")
            verb = parsed[1].upper()
            ids = [int(x) for x in re.findall(r"\((?:\d+\.)?(\d+)\)", parsed[2])]
            if verb in EXTENSIONS and (len(ids) != {"POUR":2, "SLEEP":0}.get(verb, 1)
                                       or len(set(ids)) != len(ids)):
                raise ValueError("Invalid controller targets")
            handler = runtime.controllers.get(verb)
            targets = tuple(clone.resolve(i) for i in ids)
            if (not handler or any(t is None for t in targets)
                    or handler.ready(clone, targets) is not True):
                return None
            before = snapshot(clone)
            if before != checkpoint:
                raise ValueError("Controller changed the prefix before execution")
            for tick in range(limit):
                handler.command(clone, targets, tick)
                frame = clone.physics_step()
                if (not frame or frame["tick"] != tick+1 or frame.get("teleported") is not False
                        or frame.get("contacts_reviewed") is not True):
                    return None
                if handler.finished(clone, targets) is True:
                    break
            else:
                return None
            after = snapshot(clone)
            if any(before[k] != after[k] for k in ("cursor","prefix","installation","scene")):
                raise ValueError("Controller changed reset or advanced without commit")
            if verb == "POUR":
                src, dst = map(str, ids)
                initial, final = before["fluids_ml"], after["fluids_ml"]
                if any(type(m.get(k)) not in (int,float) or not math.isfinite(m[k]) or m[k]<0
                       for m in (initial,final) for k in (src,dst)):
                    return None
                loss, gain = initial[src]-final[src], final[dst]-initial[dst]
                drained = frame.get("drained_ml")
                if (type(drained) not in (float,int) or not math.isfinite(drained)
                        or drained<0 or loss<=0 or gain<0 or not math.isclose(loss,gain+drained,abs_tol=1e-6)
                        or frame.get("spill_free") is not True):
                    return None
            if handler.verify(deepcopy(before),deepcopy(after),tuple(ids)) is not True:
                return None
            after.update(cursor=index+1, prefix=digest(script[:index+1]))
            if clone.commit(index, after["prefix"]) is not True or snapshot(clone)!=after:
                raise ValueError("Non-atomic controller transition")
            checkpoint = after
        return dict(diagnostic_only=True, checkpoint=checkpoint)


def appliance_targets(script):
    """Pin each alternate approach to its recorded action line and instance."""
    match = re.compile(r"\[(?:WALK|FIND|OPEN|CLOSE)\]\s+<dish_?washer>\s*\((?:\d+\.)?(\d+)\)",re.I)
    return [int(m[1]) if m else -1 for m in (match.fullmatch(line.strip()) for line in script)]

def continue_prefix(client, script, prefix, *, limit=600):
    """Offer a real controller handoff only after the native prefix succeeds."""
    cursor = prefix["length"]
    if prefix["status"] != "completed" or not 0 <= cursor < len(script):
        return {"status": "prefix_unavailable"}
    create = getattr(client, "synchronized_runtime", None)
    if not callable(create):
        return {"status": "checkpoint_unavailable", "cursor": cursor}
    runtime = create(script[:cursor])
    if runtime is None:
        return {"status": "checkpoint_unavailable", "cursor": cursor}
    checkpoint = runtime.export_checkpoint()
    if checkpoint is None:
        return {"status": "checkpoint_unavailable", "cursor": cursor}
    result = resume(runtime, script, cursor, checkpoint, limit=limit)
    if result is None:
        return {"status": "controller_incomplete", "cursor": cursor}
    return dict(result, status="continued", cursor=len(script))

def live_steps(script, original, reset, request_id):
    """Authorize only graph-confirmed room aliases and preceding container opens."""
    def edges(graph):
        return {(e["from_id"], e["to_id"]) for e in graph["edges"]
                if e["relation_type"] == "INSIDE"}
    both = edges(original) & edges(reset)
    rooms = {n["id"] for n in original["nodes"] if n.get("category") == "Rooms"}
    opened = set()
    room = None
    lines = []
    for line in script:
        verb = line.split("]")[0][1:].upper()
        ids = [int(i) for i in re.findall(r"\((?:\d+\.)?(\d+)\)", line)]
        obj = ids[0] if ids else -1
        check = "-"
        if verb in ("WALK","FIND"):
            if obj in rooms:
                room = obj
            elif room is not None:
                check = "agreed" if (obj,room) in both else "conflict"
                room = None
        containers = [i for i in opened if (obj,i) in both]
        allowed = containers[0] if len(containers)==1 and verb in {"GRAB","FIND","WALK"} else -1
        lines.append(f"{verb}\t{obj}\t{check}\t{allowed}\t{request_id}\n")
        if verb == "OPEN":
            opened.add(obj)
        if verb == "CLOSE":
            opened.discard(obj)
    return "".join(lines)
