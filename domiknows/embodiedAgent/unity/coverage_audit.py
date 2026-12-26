"""Audit one diagnostic trajectory per requested operation, never authorize dispatch."""
import json
from pathlib import Path
import sys

if __package__:
    from .capture import capture
    from .scan import load, analyze
else:
    from capture import capture
    from scan import load, analyze


def candidates(root, plan, index, line, live=False):
    sources=(("reconstructed24", plan), ("reconstructed24/prefix", plan),
                             ("bounded24", plan), ("isolate24", plan+"-op"+str(index)),
                             ("appliance24", plan+"-op"+str(index)))
    if live=="fixtures":
        sources+=(("extra",plan+"-op"+str(index)),("predecessor",plan+"-op"+str(index)),("sequence",plan+"-op"+str(index)),("wash",plan+"-op"+str(index)),("contact",plan+"-op"+str(index)))
    for directory,label in sources:
        source = directory.replace("24","28").replace("isolate28","isolated28") if live else directory
        if live=="fixtures":
            source=source.replace("28","30")
        folder = root/source
        trace = folder/(label+".tsv.gz")
        if not trace.exists():
            continue
        if directory in ("appliance24","isolate24","bounded24","extra","predecessor","sequence","wash","contact"):
            record = json.loads((folder/(label+".json")).read_text())
            if (record.get("key") != plan or record.get("prefix_only") is not True
                    or record.get("diagnostic_only") is not True):
                raise ValueError("Mismatched prefix "+label)
            if directory in ("extra","predecessor","sequence","wash","contact") and record.get("status")!="completed":
                continue
            if directory in ("predecessor","sequence","wash","contact"):
                if record.get("submitted")!=index+1:continue
                repair=json.loads((folder/(label+".repair.json")).read_text())
                if not repair.get("geometry_search") or not repair.get("action_plan") or len(repair["indices"])<=index or (directory=="predecessor" and repair["indices"][index]>=index):continue
            if record.get("submitted",0) <= index:
                if directory=="bounded24":
                    continue
                raise ValueError("Truncated operation prefix "+label)
        yield source,trace


def native_slots(binding, audit):
    """Only native markers can supply motion evidence, even for a shared callback."""
    indices = binding["indices"]
    if any(type(v) is not int or v < 0 for v in indices) or indices != sorted(indices):
        raise ValueError("Ambiguous operation mapping")
    drives = binding.get("drives", [])
    if len(indices) == len(set(indices)) and not any(" live-" in s for s in drives):
        return set(indices)
    if not binding.get("action_plan"):
        raise ValueError("Ambiguous operation mapping")
    if __package__:
        from .live_actions import verified_actions
    else:
        from live_actions import verified_actions
    if not verified_actions(drives, audit.read_text().splitlines()):
        return set()
    slots = set(indices)
    for slot in set(indices):
        count = indices.count(slot)
        attached = {s for s in drives if s.startswith(str(slot) + " live-")}
        if count == 1 and not attached:
            continue
        if len(attached) < count - 1:
            raise ValueError("Ambiguous operation mapping")
        # Neither the host nor the attached commands have isolated motion
        # windows. Allow an independent trace to cover this operation.
        slots.remove(slot)
    return slots


def measure(client, root, plan, operations, live=False):
    records = {}
    if len({i for i,_ in operations})!=len(operations):
        raise ValueError("Duplicate operation")
    sources = {}
    for i, line in operations:
        options = list(candidates(root,plan,i,line,live))
        # Historical cupboard calibration is tied to a dedicated OPEN prefix.
        # Select that source before measuring clearance, independent of outcome.
        if live=="fixtures" and line.startswith("[OPEN] <cupboard>"):
            options.sort(key=lambda t: t[0] != "isolated30")
        for directory,trace in options:
            sources.setdefault((directory,trace),[]).append((i,line))
    # Prefer full scripts even when a shorter replay happens to have more clearance.
    for (directory,trace), requests in sources.items():
        requests = [(i,line) for i,line in requests if i not in records]
        if not requests:
            continue
        data = load(trace)
        if data is None:
            continue
        physical={}
        if live=="fixtures":
            binding=json.loads(trace.with_suffix("").with_suffix(".repair.json").read_text())
            if binding.get("diagnostic_only") is not True:
                raise ValueError("Missing fixture provenance")
            indices=binding["indices"]
            slots=native_slots(binding,trace.with_suffix("").with_suffix(".audit"))
            for i,line in requests:
                if i>=len(indices) or indices[i] not in slots:
                    continue
                actual=line
                if binding["bound"] and line.startswith(("[OPEN]","[CLOSE]")) and line.endswith((".290)","(290)")):
                    actual=line.split()[0]+" <coffeepot> (291)"
                physical[indices[i]]=(i,line,actual)
        else:
            physical={i:(i,line,line) for i,line in requests}
        for row in capture(trace,[(j,v[2]) for j,v in physical.items()]):
            j=row["index"]
            i,logical,actual=physical[j]
            if not row["frames"] or row["skin_errors"]:
                continue
            result = analyze(client,data,j,actual)
            if result is None:
                continue
            records[i] = dict(index=i, command=logical, source=directory,
                              trace=str(trace.relative_to(root)), motion=result, avatar=row,
                              diagnostic_only=True)
    return dict(plan=plan,records=[records[k] for k in sorted(records)],
                missing=[i for i,_ in operations if i not in records])


if __name__=="__main__":
    import pybullet
    from pybullet_utils.bullet_client import BulletClient
    client=BulletClient(connection_mode=pybullet.DIRECT)
    try:
        for key,ops in json.loads(Path(sys.argv[2]).read_text()).items():
            print(json.dumps(measure(client,Path(sys.argv[1]),key,ops,"fixtures" if "--v7" in sys.argv else "--v6" in sys.argv),allow_nan=False),flush=True)
    finally:
        client.disconnect()
