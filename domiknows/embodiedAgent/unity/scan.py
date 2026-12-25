"""Audit recorded Unity motion without converting diagnostic trajectories to dispatch evidence."""
import gzip
import json
from collections import defaultdict
from pathlib import Path
import re
import sys
import numpy as np
from scipy.spatial.transform import Rotation
if __package__:
    from .geometry import solid, travel, classify
else:
    from geometry import solid, travel, classify


class Samples(defaultdict):
    """Keep world bounds tied to the exact Unity frame that emitted the pose."""
    def __init__(self):
        super().__init__(list)
        self.bounds = {}


def static_envelope(bounds):
    # The legacy player emits signed box sizes and planar zero-scale meshes.
    # A world-space outer bound is sufficient to screen a static obstacle.
    if bounds is None:
        return None
    b = np.asarray(bounds, dtype=float)
    if b.shape != (6,) or not np.isfinite(b).all() or np.any(b[3:] < b[:3]):
        return None
    span = b[3:] - b[:3]
    if not span.any():
        return None
    return (b[:3]+b[3:])/2, span/2 + 0.001


def load(path):
    parts, shapes, samples = {}, {}, Samples()
    frame, action, ended = -1, None, False
    with gzip.open(path,"rt") as lines:
        for line in lines:
            # A killed legacy animation may leave an unterminated sample.
            # Ignore the entire incomplete run, never certify a partial path.
            if not line.endswith("\n"):
                return None
            tag,*a = line.rstrip("\r\n").split("\t")
            if tag=="action":
                action = int(a[0]),a[1]
            elif tag in ("boundary","tick"):
                frame += 1
            elif tag=="part":
                parts[int(a[0])] = a[1:]
            elif tag=="shape":
                shapes[int(a[0])] = a[1:]
            elif tag in ("pose","disabled") and len(a)==11:
                samples[int(a[0])].append((frame,action,tag,tuple(map(float,a[1:]))))
            elif tag=="bounds" and len(a)==7:
                samples.bounds[(int(a[0]),frame)] = tuple(map(float,a[1:]))
            elif tag=="end":
                ended=True
    return (parts,shapes,samples) if ended else None


def refined_track(rows, radius, resolution):
    """Bound translation plus shortest-arc rotation on each measured segment."""
    if resolution is None:
        yield from rows
        return
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Invalid spatial resolution")
    from scipy.spatial.transform import Slerp
    previous = rows[0]
    yield previous
    for current in rows[1:]:
        a, b = np.asarray(previous[-1]), np.asarray(current[-1])
        count = int(np.ceil(travel(a, b, radius) / resolution))
        if count > 10000:
            raise ValueError("Discontinuous fixture track")
        if count > 1:
            rotation = Slerp([0, 1], Rotation.from_quat([a[3:7], b[3:7]]))
            for j in range(1, count):
                t = j / count
                pose = a + t * (b - a)
                pose[3:7] = rotation(t).as_quat()
                yield (*current[:3], pose)
        yield current
        previous = current


def analyze(p, data, index, line, *, release_test=None, resolution=None, payload_test=None, held_ids=(), snapshot=False):
    parts,shapes,samples = data
    ids = list(map(int,re.findall(r"\((?:\d+\.)?(\d+)\)",line)))
    verb = line.split("]")[0][1:]
    marker = index, "PUTBACK" if verb=="PUTIN" else verb
    active = {i:[r for r in v if r[1]==marker] for i,v in samples.items()
              if parts[i][0]==str(ids[0]) and parts[i][4]=="False"}
    movers = {i:v for i,v in active.items() if len(set(r[3] for r in v))>1}
    if snapshot:
        if not payload_test or verb!="PUTBACK" or index is not None:
            raise ValueError("Invalid snapshot request")
        movers={i:samples[i][-1:] for i in active if shapes[i][4]!="empty" and samples[i]}
    if not movers:
        return None
    p.resetSimulation()
    start = min(v[0][0] for v in movers.values())
    end = max(v[-1][0] for v in movers.values())
    if snapshot:
        start=end=1+max(v[-1][0] for v in samples.values() if v)
    bodies,missing,dynamic,inactive = {},[],[],[]
    held_envelopes=[]
    omissions=[]
    envelopes=[]
    def omit(i,reason):
        missing.append(i)
        omissions.append({"entity":parts[i][1],"part":parts[i][2],"id":i,
                          "shape":shapes[i][4],"reason":reason})
    for i,series in samples.items():
        if parts[i][4]!="False":
            continue
        before = [r for r in series if r[0]<start]
        changed = [r for r in series if start<=r[0]<=end]
        if shapes[i][4]=="empty":
            continue
        if payload_test and i not in movers and parts[i][0] in held_ids:
            from .carried_payload import swept_obstacle
            if snapshot:
                from .recovery import hold
                tracked=hold(p,parts[i][0],shapes[i][4:],before)
            else:
                tracked = swept_obstacle(p, parts[i][0], shapes[i][4:], before, changed)
            if tracked is not None:
                bodies[i], envelope = tracked
                held_envelopes.append(envelope)
                continue
            omit(i,"unbounded second grasp")
            continue
        if (i not in movers and before and before[-1][2]=="disabled"
                and all(r[2]=="disabled" and r[3]==before[-1][3] for r in changed)):
            inactive.append(i)
            continue
        if i not in movers and changed:
            dynamic.append(i)
            continue
        if not before or i not in movers and before[-1][2]=="disabled":
            omit(i,"no initial pose" if not before else "initially disabled")
            continue
        pose = before[-1][3]
        kind = shapes[i][4]
        if any(r[3][7:]!=pose[7:] for r in changed):
            # Unity transform reparenting can introduce tiny float roundoff.
            if any(not np.allclose(r[3][7:],pose[7:],rtol=1e-5,atol=1e-7) for r in changed):
                omit(i,"scale changed")
                continue
        fields = shapes[i][4:]
        # Bullet does not support concave-concave distance queries. Bound
        # a moving concave payload with its convex hull. Intersections of
        # this outer approximation require a narrow-phase mesh test.
        if kind=="mesh" and i in movers:
            fields = ["convex",fields[1]]
            kind = "mesh_hull"
        shape = solid(p,fields,np.array(pose[7:]))
        if shape is None and i not in movers and not changed:
            envelope=static_envelope(getattr(samples,"bounds",{}).get((i,before[-1][0])))
            if envelope is None and kind in ("mesh","convex") and 0 in pose[7:]:
                # A planar screen may lack a native bounds record after reactivation.
                # Project the recorded local vertices using its actual scale.
                if __package__:
                    from .capture import bounds
                else:
                    from capture import bounds
                low,high=bounds(fields,(pose[:3],pose[3:7],np.asarray(pose[7:])))
                envelope=static_envelope((*low,*high))
            if envelope is not None:
                center,half=envelope
                pose=(*center,0.,0.,0.,1.,1.,1.,1.)
                shape=(p.createCollisionShape(p.GEOM_BOX,halfExtents=half.tolist()),float(np.linalg.norm(half)))
                kind="static_outer_bound"
                envelopes.append(i)
        if shape is None:
            omit(i,"unsupported or degenerate shape")
            continue
        body = p.createMultiBody(baseMass=0,baseCollisionShapeIndex=shape[0],
                                 basePosition=pose[:3],baseOrientation=pose[3:7])
        bodies[i] = body,pose,shape[1],kind
    fixed = {v[0]:i for i,v in bodies.items() if i not in movers}
    def role(j):
        other = int(parts[j][0])
        if other==ids[0]:
            return "fixture"
        if len(ids)>1 and other==ids[1]:
            return "receiver"
        return "external" if other>=0 else "unassigned"
    out = dict(index=index,command=line,marker=marker[1],diagnostic_only=True,
               moving=len(movers),inactive=len(inactive),missing=len(missing),omissions=omissions,envelopes=envelopes,dynamic=len(dynamic),fixed=len(fixed),tracks=[])
    for i in movers.keys() & bodies.keys():
        body,initial,radius,kind = bodies[i]
        last=initial
        gap_samples,steps=[],[]
        peaks={}
        first=None
        for f,_,phase,pose in refined_track([(start-1,None,"initial",initial)]+movers[i],radius,resolution):
            p.resetBasePositionAndOrientation(body,pose[:3],pose[3:7])
            lo,hi = map(np.array,p.getAABB(body))
            gap=.1
            for other,_ in p.getOverlappingObjects(lo-.1,hi+.1) or ():
                if other not in fixed:
                    continue
                j=fixed[other]
                label=role(j)
                hits=p.getClosestPoints(body,other,.1)
                if not hits:
                    continue
                distance=min(h[8] for h in hits)
                if label in ("external","unassigned"):
                    gap=min(gap,distance)
                    if first is None and distance<-.001:
                        first=dict(frame=f-start,object=parts[j][1],angle_deg=float(np.degrees(
                            (Rotation.from_quat(pose[3:7])*Rotation.from_quat(initial[3:7]).inv()).magnitude())))
                if distance<-.001:
                    key="|".join((phase,label,parts[j][1]))
                    peaks[key]=max(peaks.get(key,0),round(-distance,6))
            if gap_samples:
                steps.append(travel(last,pose,radius))
            gap_samples.append(gap)
            last=pose
        out["tracks"].append(dict(shape=kind,part=i,parent=shapes[i][1],first=first,peaks=peaks,
            samples=len(gap_samples),gap_m=min(gap_samples),max_step_m=max(steps),
            external=classify(gap_samples,steps,.001)))
    if payload_test:
        out["held_envelopes"]=held_envelopes
    if payload_test and len(ids)==2 and len(movers)>1 and movers.keys() <= bodies.keys():
        out["payload_trial"]=payload_test(p,None,ids[1],parts,shapes,bodies,movers)
    if payload_test and len(ids)==2 and len(movers)==1:
        i=next(iter(movers))
        if i in bodies:
            out["payload_trial"]=payload_test(p,i,ids[1],parts,shapes,bodies,movers[i])
    # Placement trials use a separate diagnostic clone and assumed material
    # constants. Never attach these simulations to the evidence controller.
    if not payload_test and verb=="PUTBACK" and len(ids)==2 and len(movers)==1:
        i=next(iter(movers))
        if i in bodies and bodies[i][3]=="box":
            out["trial"]=surface_trial(p,i,ids[1],parts,shapes,bodies,movers[i][-1][3],release_test=release_test)
    return out


def surface_trial(p,i,receiver,parts,shapes,bodies,final,*,release_test=None):
    if __package__:
        from .geometry import placement_search
    else:
        from geometry import placement_search
    surfaces=[]
    for j,(b,pose,_,kind) in bodies.items():
        if parts[j][0]!=str(receiver) or kind!="box":
            continue
        axes=Rotation.from_quat(pose[3:7]).as_matrix()
        if np.min(np.max(abs(axes),axis=0)) < .99999:
            continue
        low,high=map(np.asarray,p.getAABB(b))
        center=(low+high)/2
        surfaces.append((float(np.linalg.norm(center-np.asarray(final[:3]))),b,low,high))
    trial=dict(diagnostic_only=True,mass_kg=.1,friction=.4,assumed_compatible=True,
               candidates=0,accepted_pose=None)
    if not surfaces:
        return trial
    body,pose,_,_=bodies[i]
    p.removeBody(body)
    payload=solid(p,shapes[i][4:],np.asarray(pose[7:]))[0]
    occupants={v[0] for j,v in bodies.items() if j!=i}
    for _,support,lo,hi in sorted(surfaces,key=lambda x:x[0])[:3]:
        floor=[lo[0],hi[1],lo[2]]
        trial["candidates"]+=1
        candidate=placement_search(p,payload,support,(floor,hi+[0,.5,0]),mass=.1,
                        friction=.4,mode="support",occupants=occupants,material_compatible=True,release_test=release_test)
        if candidate:
            trial["accepted_pose"]=candidate
            break
    return trial


if __name__=="__main__":
    from pybullet_utils.bullet_client import BulletClient
    import pybullet
    client=BulletClient(connection_mode=pybullet.DIRECT)
    folder=Path(sys.argv[1])
    items=json.loads(Path(sys.argv[2]).read_text())
    for k,ops in items.items():
        path=folder/(k+".tsv.gz")
        source="full"
        if not path.exists():
            path=folder/"prefix"/path.name
            source="prefix"
        data=load(path) if path.exists() else None
        if data is None and source=="full":
            fallback=folder/"prefix"/path.name
            if fallback.exists():
                source="prefix"
                data=load(fallback)
        records=[]
        for i,line in ops if data else []:
            result=analyze(client,data,i,line)
            if result:
                records.append(result)
        print(json.dumps(dict(plan=k,source=source,records=records)),flush=True)
    client.disconnect()
