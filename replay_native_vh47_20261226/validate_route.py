"""Independently verify alternate native checkpoints for the vh47 replay."""
import gzip
import json
from hashlib import sha256
from pathlib import Path

from domiknows.embodiedAgent.unity.calibrated_fixtures import event, evaluate, valid
from domiknows.embodiedAgent.unity.live_actions import verified_actions
from domiknows.embodiedAgent.unity.selection_evidence import same_operations
from domiknows.embodiedAgent.unity.session import digest


def verify_return_route(row, repair, audit, markers, graph):
    """Check that the glass returns to the hand after a metered pour and before CLOSE."""
    i = row["index"]
    assert row["action"] == "close" and i >= 2
    fixture = row["subject"]
    events = row["events"]
    verb, (receiver, source) = events[-1]
    assert verb == "pour" and events[-2] == ["grab", [source]]
    assert ["open", [fixture]] in events and ["grab", [receiver]] in events
    commands = list(map(event, repair["native_commands"]))
    assert commands[:i-1] == events[:-1]
    walk, (waypoint,) = commands[-3]
    assert walk == "walk"
    name, number = waypoint.rsplit("_", 1)
    assert any(n["id"] == int(number) and n["class_name"] == name for n in graph["nodes"])
    assert commands[i-1:] == [
        ["putobjback", [receiver]], ["find", [receiver]],
        ["putobjback", [source]], ["find", [receiver]], ["grab", [receiver]],
        ["walk", [waypoint]], ["find", [fixture]], ["close", [fixture]],
    ]
    close = len(commands)-1
    assert repair["indices"] == [*range(i-1), i, close]
    drive = f"{i} live-POUR:{i-1} {source.rsplit('_',1)[1]} {receiver.rsplit('_',1)[1]}"
    assert repair["drives"] == [drive] and verified_actions([drive], audit)
    phases = {(int(j), phase) for j, phase, start, end in map(str.split, markers) if int(end)>int(start)}
    assert {(i-1,"PUTBACK"), (i+1,"PUTBACK"), (i+3,"GRAB"), (close,"CLOSE")} <= phases
    measured = row["measurement"]
    assert measured["native_index"] == close and measured["avatar_clear"]
    assert len(measured["carried"]) == 1
    held, = measured["carried"]
    assert held["owner"] == receiver.rsplit("_",1)[1] and "CLOSE" in held["phases"]


def verify_capture(folder, row, scene):
    p = Path(folder) / f"{row['plan']}-op{row['index']}"
    def read(ext):
        return p.with_suffix(ext).read_bytes()
    result = json.loads(read(".json"))
    assert result["key"] == row["plan"] and result["status"] == "completed"
    assert result["prefix_only"] is True
    assert result["submitted"] == row["index"] + (row["source"] in ("contact","isolated30"))
    graph = json.loads(gzip.decompress(read(".graph.gz")))
    assert digest(graph) == scene["geometry"] == row["reset"]
    assert sha256(read(".audit")).hexdigest() == row["audit"]
    assert sha256(read(".tsv.gz")).hexdigest() == row["trace"]
    repair = json.loads(read(".repair.json"))
    if row["action"] == "close":
        verify_return_route(row, repair, read(".audit").decode().splitlines(),
                            read(".ftaa_script.txt").decode().splitlines(), graph)
    else:
        assert not repair["drives"]
        events = row["events"] + ([event(row["command"])] if row["source"] == "contact" else [])
        assert same_operations(events, repair["native_commands"], repair["indices"])
    assert valid(row, scene) and evaluate(row)

