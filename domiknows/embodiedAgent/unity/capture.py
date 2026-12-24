"""Sampled, diagnostic-only Unity avatar and moving-object coverage."""
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
if __package__:
    from .geometry import vector
else:
    from geometry import vector


def bounds(fields, pose):
    kind = fields[0]
    position, rotation, scale = pose
    axes = Rotation.from_quat(rotation).as_matrix()
    if kind in {"box","capsule","sphere"}:
        center = position+axes@(vector(fields[1])*scale)
        if kind=="box":
            half = abs(axes)@(abs(scale)*vector(fields[2])/2)
        elif kind=="capsule":
            axis = int(fields[4])
            radius = float(fields[2])*max(np.delete(abs(scale),axis))
            half = radius+abs(axes[:,axis])*max(0.,float(fields[3])*abs(scale[axis])/2-radius)
        else:
            half = np.ones(3)*max(abs(scale))*float(fields[2])
    elif kind in {"mesh","convex"}:
        import base64
        raw = base64.b64decode(fields[1],validate=True)
        n = int.from_bytes(raw[:4],"little")
        v = np.frombuffer(raw,"<f4",count=n*3,offset=4).reshape(-1,3)
        v = (v*scale)@axes.T+position
        return v.min(axis=0),v.max(axis=0)
    else:
        return None
    return center-half,center+half


def gap(a,b):
    separation = np.maximum(a[0]-b[1], b[0]-a[1])
    if not np.isfinite(separation).all():
        raise ValueError("Invalid volume")
    return float(np.linalg.norm(np.maximum(0,separation)))


def swept(a,b):
    """Enclose both endpoint volumes and their linear interpolation."""
    return np.minimum(a[0],b[0]),np.maximum(a[1],b[1])


def capture(path, requests):
    owners,geometry,poses,enabled = {},{},{},{}
    changed,rendered = defaultdict(set),defaultdict(list)
    phases=defaultdict(list)
    current=None
    errors=0
    ended=False
    inventory=[]
    with gzip.open(path,"rt") as lines:
        for line in lines:
            tag,*a=line.rstrip("\r\n").split("\t")
            if tag=="action":
                current=(int(a[0]),a[1])
            elif tag=="inventory":
                inventory.append((int(a[0]),int(a[1])))
            elif tag=="part" and a[5]=="False":
                owners[a[0]]=int(a[1])
            elif tag=="shape":
                geometry[a[0]]=a[5:]
            elif tag=="phase" and a[1] in owners:
                phase,i,state,tick,frame=a[:5]
                if phase!="action":
                    changed[current].add(i)
                phases[current].append((int(frame),i,state,tuple(np.fromstring(s.strip("()"),sep=",") for s in a[5:8])))
            elif tag=="envelope":
                rendered[current].append((int(a[1]),(a[2],a[3]),(vector(a[4]),vector(a[5]))))
            elif tag=="failed":
                errors+=1
            elif tag=="end":
                ended=True
    if not ended:
        return []
    ops={(i,"PUTBACK" if line.startswith("[PUTIN]") else line.split("]")[0][1:]):line for i,line in requests}
    results=[]
    for action,updates in phases.items():
        line=ops.get(action)
        moving=set()
        if line:
            target=int(re.search(r"\((?:\d+\.)?(\d+)\)",line)[1])
            moving={i for i in changed[action] if owners[i]==target}
        if not moving:
            for _,i,state,pose in updates:
                poses[i]=pose
                enabled[i]=state
            continue
        by_frame=defaultdict(list)
        for frame,part,volume in rendered[action]:
            by_frame[frame].append((part,volume))
        other=changed[action]-moving
        pending=iter(updates)
        update=next(pending,None)
        overlaps=set()
        samples=0
        unavailable=set()
        dynamic_hits=set()
        interval_hits=set()
        previous={}
        missing_intervals=0
        min_gap=None
        last_frame=None
        for frame,skin in sorted(by_frame.items()):
            while update and update[0]<=frame:
                _,i,state,pose=update
                poses[i]=pose
                enabled[i]=state
                update=next(pending,None)
            obstacles={}
            for i in moving | other:
                if i not in poses:
                    unavailable.add(i)
                    continue
                if i not in moving and enabled[i]!="3":
                    continue
                b=bounds(geometry[i],poses[i])
                if b is None:
                    unavailable.add(i)
                else:
                    obstacles[i]=b
            current={}
            if last_frame is not None and frame!=last_frame+1:
                missing_intervals+=1
            last_frame=frame
            for i in moving & obstacles.keys():
                for label,b in skin:
                    samples+=1
                    distance=gap(obstacles[i],b)
                    min_gap=distance if min_gap is None else min(min_gap,distance)
                    if distance<=.001:
                        overlaps.add(label[1])
                    pair=(i,label)
                    current[pair]=(obstacles[i],b)
                    if pair in previous:
                        old_part,old_body=previous[pair]
                        if gap(swept(old_part,obstacles[i]),swept(old_body,b))<=.001:
                            interval_hits.add(label[1])
                for j in other & obstacles.keys():
                    if gap(obstacles[i],obstacles[j])<=.001:
                        dynamic_hits.add(owners[j])
            if previous and current.keys()!=previous.keys():
                missing_intervals+=1
            previous=current
        for _,i,state,pose in updates:
            poses[i]=pose
            enabled[i]=state
        results.append(dict(index=action[0],marker=action[1],command=line,frames=len(by_frame),
            sampled_gap_m=min_gap,interval_candidates=sorted(interval_hits),
            coverage_changes=missing_intervals,comparisons=samples,animated_parts=sorted(overlaps),other_moving=len(other),
            dynamic_candidates=sorted(dynamic_hits),missing=len(unavailable),skin_errors=errors,
            inventory=inventory[0],diagnostic_only=True))
    return results


if __name__=="__main__":
    root=Path(sys.argv[1])
    for k,ops in json.load(open(sys.argv[2])).items():
        found={}
        for folder in (root,root/"prefix",root.parent/("bounded24" if root.name=="reconstructed24" else "bounded22")):
            path=folder/(k+".tsv.gz")
            if path.exists():
                for row in capture(path,ops):
                    found.setdefault(row["index"],dict(row,source=folder.name))
        print(json.dumps(dict(plan=k,records=list(found.values()))),flush=True)