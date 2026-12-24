"""Freeze the reconstructed scene and compare it with a separate run."""
from hashlib import sha256
import json
import gzip
from pathlib import Path
import re
import sys


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def first_frame(path):
    parts,shape,pose,links={},{},{},{}
    with gzip.open(path,"rt") as stream:
        for line in stream:
            tag,*a=line.rstrip("\r\n").split("\t")
            if tag=="tick":
                break
            if tag=="live":
                links[a[0]]=a[1:]
            elif tag=="part":
                parts[a[0]]=a[1:]
            elif tag=="shape":
                shape[a[0]]=digest(a[5:])
            elif tag in ("pose","disabled"):
                pose.setdefault(a[0],a[1:])
    rows={}
    for i,part in parts.items():
        if i not in shape or i not in pose:
            raise ValueError("Incomplete initial collider record")
        rows.setdefault(part[0],[]).append(dict(identity=part[1:],shape=shape[i],
            transform=pose[i],binding=links.get(i)))
    return {k:sorted(v,key=digest) for k,v in rows.items()}


def signature(rows):
    return sorted(digest([r["identity"],r["shape"],r["transform"]]) for r in rows
                  if not r["binding"] or r["binding"][2]=="True")


def checkpoints(audit, state):
    """Match closed holds to actual resumes by physics tick, including repeated ticks."""
    events = audit.read_text().splitlines() if audit.exists() else []
    resumes = [int(e.split("\t")[2]) for e in events if e.startswith("resume\t")]
    holds = []
    opened = None
    if state.exists():
        with state.open() as stream:
            for line in stream:
                fields = line.rstrip().split("\t")
                if fields[:2] == ["checkpoint","hold"]:
                    if opened is not None:
                        raise ValueError("Nested hold")
                    opened = int(fields[3])
                elif fields == ["checkpointdone","hold"] and opened is not None:
                    holds.append(opened)
                    opened = None
                elif fields[0] == "snapshoterror":
                    raise ValueError("Incomplete checkpoint")
    if opened is not None or holds[:len(resumes)] != resumes or len(holds)-len(resumes)>1:
        raise ValueError("Checkpoint mismatch")
    return dict(holds=len(holds), resumed=len(resumes), diagnostic_only=True,
                state_sha256=file_hash(state) if state.exists() else None)


def inventory(root,prior,items,player=Path("observation"), *, recovery=False, live=False, fixtures=False):
    live = live or fixtures
    recovery = recovery or live
    assets=root/"legacy"/"exec_linux_07_01_Data"
    installation={n:file_hash(assets/n) for n in ("Managed/Assembly-CSharp.dll",
        "level0","resources.assets","globalgamemanagers","sharedassets0.assets")}
    installation["control_instrumentation"]={n:file_hash(Path("observation")/n)
                                     for n in ("Observer.dll","Assembly-CSharp.dll")}
    installation["instrumentation"]={n:file_hash(player/n) for n in installation["control_instrumentation"]}
    output={}
    for k in prior:
        directory=root/("reconstructed30" if fixtures else "reconstructed28" if live else "reconstructed24" if recovery else "reconstructed22")
        result=json.loads((directory/(k+".json")).read_text())
        if result["key"]!=k or result.get("diagnostic_only") is not True:
            raise ValueError("Mismatched Unity outcome")
        row=dict(status=result["status"],modified=result.get("modified"),
                 graph=prior[k]["graph"],scene=prior[k]["scene"],sources={})
        if digest(json.loads((root/"inputs"/(k+".json")).read_text()))!=row["graph"]:
            raise ValueError("Wrong original graph")
        output[k]=row
        if result['status']=="scene_incomplete":
            continue
        targets={i for _,line in items.get(k,[]) for i in re.findall(r"\((?:\d+\.)?(\d+)\)",line)}
        for label,folder,old in (("full",directory,root/"reconstructed20"),
                                  ("prefix",directory/"prefix",root/"reconstructed20"/"prefix"),
                                  ("bounded",root/("bounded30" if fixtures else "bounded28" if live else "bounded24" if recovery else "bounded22"),root/"bounded20")):
            if recovery:
                old = root / ("bounded22" if label=="bounded" else "reconstructed22")
                if live:
                    old=root.parent/"vh26root"/"virtualhome"/("bounded24" if label=="bounded" else "reconstructed24")
                if fixtures:
                    old=root/("bounded28" if label=="bounded" else "reconstructed28")
                if label=="prefix":
                    old=old/"prefix"
            graph=folder/(k+".graph.gz")
            if not graph.exists():
                continue
            with gzip.open(graph) as f:
                reset=json.load(f)
            source=dict(geometry=digest(reset),compared=[],mismatched=[],unavailable=[],
                nodes={str(n["id"]):[n.get("prefab_name"),n.get("bounding_box")]
                       for n in reset["nodes"] if str(n["id"]) in targets})
            if recovery:
                audit=folder/(k+".audit")
                if live:
                    source["controller"]=checkpoints(audit, folder/(k+".state"))
                if fixtures:
                    evidence=json.loads((folder/(k+".repair.json")).read_text())
                    if evidence.get("diagnostic_only") is not True:
                        raise ValueError("Unmarked fixture repair")
                    events=audit.read_text().splitlines() if audit.exists() else []
                    evidence["placement"]=[s for s in events if s.startswith(("fixture-","layout-skipped"))]
                    source["fixtures"]=evidence
                if audit.exists():
                    source["audit_sha256"]=file_hash(audit)
            row["sources"][label]=source
            trace=folder/(k+".tsv.gz")
            if not trace.exists():
                continue
            current=first_frame(trace)
            source["inventory"]=digest(current)
            source["targets"]={i:current.get(i,[]) for i in sorted(targets)}
            previous=old/trace.name
            reference=first_frame(previous) if previous.exists() else {}
            for i in sorted(targets):
                before,after=signature(reference.get(i,[])),signature(current.get(i,[]))
                status="unavailable" if not before or not after else "compared" if before==after else "mismatched"
                source[status].append(i)
    return dict(installation=installation,scenes=output,diagnostic_only=True)


if __name__=="__main__":
    fixtures="--v7" in sys.argv
    if fixtures:
        sys.argv.remove("--v7")
    live="--v6" in sys.argv
    if live:
        sys.argv.remove("--v6")
    recovery="--v5" in sys.argv
    if recovery:
        sys.argv.remove("--v5")
    result=inventory(Path(sys.argv[1]),json.load(open(sys.argv[2])),json.load(open(sys.argv[3])),
                     Path(sys.argv[4]) if len(sys.argv)>4 else Path("observation"), recovery=recovery,live=live,fixtures=fixtures)
    print(json.dumps(dict(manifest=result,sha256=digest(result)),allow_nan=False))