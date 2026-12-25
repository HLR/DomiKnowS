"""Distance queries on immutable snapshots of the Unity player, in Unity Y-up axes."""
import base64
import math
import numpy as np
from scipy.spatial.transform import Rotation


def vector(value):
    v = np.array([float(i) for i in value.strip("()").split(",")])
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Invalid collider vector")
    return v


def solid(p, fields, scale):
    kind, *data = fields
    s = np.abs(scale)
    if not np.all(np.isfinite(s)) or min(s) <= 0:
        return None
    rotation = [0,0,0,1]
    center = np.zeros(3)
    if kind in {"box","sphere","capsule"}:
        center = vector(data[0])*scale
    if kind == "box":
        half = vector(data[1])*s/2
        if min(half)<=0:
            return None
        radius = np.linalg.norm(half)
        args = dict(shapeType=p.GEOM_BOX,halfExtents=half.tolist())
    elif kind == "sphere":
        radius = float(data[1])*max(s)
        args = dict(shapeType=p.GEOM_SPHERE,radius=radius)
    elif kind == "capsule":
        axis = int(data[3])
        r = float(data[1])*max(np.delete(s,axis))
        length = max(0.,float(data[2])*s[axis]-2*r)
        rotation = Rotation.from_euler("xy",[(0,90),(-90,0),(0,0)][axis],degrees=True).as_quat()
        radius = length/2+r
        args = dict(shapeType=p.GEOM_CAPSULE,radius=r,height=length)
    elif kind in {"mesh","convex"}:
        blob = base64.b64decode(data[0], validate=True)
        n = int.from_bytes(blob[:4],"little")
        vertices = np.frombuffer(blob,"<f4",count=n*3,offset=4).reshape(-1,3)*scale
        triangles = np.frombuffer(blob,"<i4",offset=4+12*n).reshape(-1,3)
        if n<3 or not np.isfinite(vertices).all() or not len(triangles) or triangles.min()<0 or triangles.max()>=n:
            raise ValueError("Malformed Unity mesh")
        radius = np.linalg.norm(vertices,axis=1).max()
        args = dict(shapeType=p.GEOM_MESH,vertices=vertices.tolist())
        if kind=="mesh":
            if np.prod(scale)<0:
                triangles = triangles[:,::-1]
            args.update(indices=triangles.flatten().tolist(), flags=p.GEOM_FORCE_CONCAVE_TRIMESH)
    else:
        return None
    if radius<=0 or not math.isfinite(radius):
        return None
    shape = p.createCollisionShape(**args,collisionFramePosition=center.tolist(),
                                   collisionFrameOrientation=list(rotation))
    if shape<0:
        return None
    return shape, float(radius+np.linalg.norm(center))


def travel(before, after, radius):
    """Upper bound for a linear translation and shortest-arc rotation segment only."""
    a,b = before[:3],after[:3]
    angle = (Rotation.from_quat(after[3:7])*Rotation.from_quat(before[3:7]).inv()).magnitude()
    return float(np.linalg.norm(np.subtract(a,b))+radius*angle)


def classify(gaps, bounds, margin):
    """Fail closed across intervals where the two endpoint bounds leave a gap."""
    if (len(gaps)<2 or len(bounds)!=len(gaps)-1 or
            not all(math.isfinite(x) for x in [*gaps,*bounds,margin]) or min(*bounds,margin)<0):
        raise ValueError("Invalid gap trajectory")
    if min(gaps)<0:
        return "overlap"
    if min(gaps)<=margin or any(a+b<=delta+2*margin for a,b,delta in zip(gaps,gaps[1:],bounds)):
        return "uncertain"
    return "bounded"


def release_trial(p, shape, pose, support, mass, friction, duration=1., bounds=None, drift=None, settled=None, convex_support=False):
    """Drop a calibrated rigid payload on an isolated Y-up clone and observe final support."""
    if not (0<mass<1e4 and 0<=friction<=10 and .25<=duration<=5):
        raise ValueError("Invalid release setup")
    p.setGravity(0,-9.81,0)
    p.setTimeStep(1/240)
    body = p.createMultiBody(baseMass=mass,baseCollisionShapeIndex=shape,
                             basePosition=list(pose[:3]),baseOrientation=list(pose[3:7]))
    try:
        p.changeDynamics(body,-1,lateralFriction=friction)
        stable = 0
        for _ in range(round(240*duration)):
            p.stepSimulation()
            contacts = p.getContactPoints(bodyA=body)
            if any(c[2]!=support or c[7][1]<.95 or c[8]<-.001 for c in contacts):
                return False
            v,w = p.getBaseVelocity(body)
            stable = stable+1 if contacts and np.linalg.norm(v)<.01 and np.linalg.norm(w)<.05 else 0
        box=p.getAABB(body)
        result_bounds=box
        if bounds is not None:
            a,b = map(np.asarray,box)
            if convex_support:
                # A rotated convex hull's broad-phase box includes padding.
                # Resolve only the floor axis with the actual contact distance.
                floor=p.getAABB(support)[1][1]
                witness=p.getClosestPoints(body,support,.001)
                if (abs(floor-bounds[0][1])>1e-6 or not witness or
                    any(c[7][1]<.99999 or c[8]<-.001 for c in witness)):
                    return False
                a[1]=floor+min(c[8] for c in witness)
                result_bounds=[a.tolist(),b.tolist()]
            if np.any(a<np.asarray(bounds[0])-.001) or np.any(b>np.asarray(bounds[1])+.001):
                return False
        if drift is not None:
            # Vertical settling is already checked by the support and bounds tests.
            delta = np.subtract(p.getBasePositionAndOrientation(body)[0],pose[:3])
            drift.append(float(np.linalg.norm(delta[[0,2]])))
        if settled is not None and stable>=25:
            slot=dict(pose=p.getBasePositionAndOrientation(body),bounds=result_bounds)
            if convex_support:
                slot["collision_bounds"]=box
            settled.append(slot)
        return stable>=25
    finally:
        p.removeBody(body)


def placement_search(p, shape, support, bounds, *, mass, friction, mode, occupants,
                     material_compatible, aperture=None, margin=.002, release_test=None):
    """Search an observed empty region in a disposable, static Y-up receiver clone.

    The return value is a proposal. A controller must still approach, release
    and settle on the actual clone under the selected prefix.
    """
    if material_compatible is not True:
        return None
    if mode not in {"inside","support"} or not math.isfinite(margin) or margin<=0:
        raise ValueError("Invalid placement geometry")
    low, high = map(np.asarray,bounds)
    if low.shape!=(3,) or high.shape!=(3,) or not np.isfinite([low,high]).all() or np.any(low>=high):
        raise ValueError("Invalid occupancy bounds")
    if mode=="inside" and (aperture is None or len(aperture)!=2 or not np.isfinite(aperture).all()):
        return None
    occupants = set(occupants)
    all_bodies = {p.getBodyUniqueId(i) for i in range(p.getNumBodies())}
    if occupants | {support} != all_bodies or any(p.getDynamicsInfo(b,-1)[0] for b in all_bodies):
        raise ValueError("Incomplete or moving placement clone")
    for yaw in (0.,math.pi/2):
        quat = Rotation.from_euler("y",yaw).as_quat().tolist()
        probe = p.createMultiBody(baseMass=0,baseCollisionShapeIndex=shape,baseOrientation=quat)
        proposals = []
        try:
            a,b = map(np.asarray,p.getAABB(probe))
            size = b-a
            if np.any(size+2*margin>high-low):
                continue
            if mode=="inside" and np.any(size[[0,2]]+2*margin>aperture):
                continue
            span = high-low-size-2*margin
            for x,z in [(0,0),(.45,0),(-.45,0),(0,.45),(0,-.45)]:
                pos = (low+high-a-b)/2 + np.array([x,0,z])*span
                pos[1] = low[1]-a[1]+margin
                p.resetBasePositionAndOrientation(probe,pos.tolist(),quat)
                if any(p.getClosestPoints(probe,other,margin) for other in occupants-{support}):
                    continue
                if p.getClosestPoints(probe,support,0):
                    continue
                proposals.append(tuple(pos)+tuple(quat))
        finally:
            p.removeBody(probe)
        for pose in proposals:
            if (release_test or release_trial)(p,shape,pose,support,mass,friction,bounds=bounds):
                return pose
    return None
