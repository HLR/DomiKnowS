"""Audit collider coverage. A Unity overlap stream alone cannot certify clearance."""
import gzip
import json
import re
import sys
from pathlib import Path
from collections import defaultdict


def assess(lines, requests):
    owners, markers = {}, defaultdict(list)
    for line in lines:
        tag, *a = line.rstrip("\r\n").split("\t")
        if tag == "part":
            owners[int(a[0])] = int(a[1])
        elif tag == "action":
            active = (int(a[0]), a[1])
            markers[active]
        elif tag == "start":
            active = None
        elif active and tag in {"pose","disabled","overlap","shadow","unmeasured"}:
            markers[active].append((tag,a))
    for op in requests:
        if op["rule"] not in {"necessary_sweep_clear","transfer_compatible"}:
            continue
        index, command = op["index"], op["command"]
        verb = command.split("]")[0][1:]
        ids = list(map(int,re.findall(r"\((?:\d+\.)?(\d+)\)",command)))
        target = ids[0]
        receiver = ids[1] if len(ids)>1 else None
        marker = next((v for v in [verb]+(["PUTBACK"] if verb=="PUTIN" else [])
                       if (index,v) in markers), None)
        events = markers.get((index,marker),())
        poses = defaultdict(set)
        carried = set()
        for tag,a in events:
            if tag in {"pose","disabled"} and owners.get(int(a[0])) == target:
                poses[int(a[0])].add(tuple(map(float,a[1:])))
                if tag=="disabled":
                    carried.add(int(a[0]))
        moving = {i for i,p in poses.items() if len(p)>1}
        contacts = {}
        unknown = set()
        for tag,a in events:
            if tag not in {"overlap","shadow","unmeasured"}:
                continue
            p,q = map(int,a[:2])
            if q in moving:
                p,q = q,p
            if p not in moving:
                continue
            other = owners.get(q,-1)
            if tag=="unmeasured" or other<0:
                unknown.add((p,q))
                continue
            role = "mount_candidate" if other==target else "receiver" if other==receiver else "external"
            contacts[role] = max(contacts.get(role,0.),float(a[2]))
        missing = ["signed_gap","material","support","release"] if receiver is not None else [
                   "signed_gap","calibrated_mount","sweep_endpoints"]
        if marker!=verb:
            missing.append("exact_action")
        if not moving:
            missing.append("trajectory")
        if unknown:
            missing.append("contact_identity_or_depth")
        yield dict(index=index,command=command,target=target,receiver=receiver,marker=marker,
                   moving=len(moving),disabled_moving=len(carried & moving),penetration_m=contacts,
                   unknown_pairs=len(unknown),missing=missing,diagnostic_only=True)


if __name__=="__main__":
    root = Path(sys.argv[1])
    requests = json.loads(Path(sys.argv[2]).read_text())
    for row in map(json.loads,sys.stdin):
        k = row["key"]
        if "trace" in row:
            with gzip.open(root/(k+".tsv.gz"),"rt") as lines:
                records = list(assess(lines,requests[k]))
        else:
            records = list(assess([],requests[k]))
        print(json.dumps(dict(key=k,operations=records)))
