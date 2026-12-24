"""Bind a preflight to independently supplied coverage and material calibration."""
import math
from copy import deepcopy


def within(value, limits):
    if (type(value) not in (int,float) or len(limits)!=2 or
            not all(type(v) in (int,float) and math.isfinite(v) for v in [value,*limits])):
        return False
    return limits[0]<=value<=limits[1]


def qualify(data, calibration):
    """Return conservative per-tick gaps. A diagnostic replay is never a certificate."""
    if not calibration or calibration.get("diagnostic_only") or data.get("diagnostic_only"):
        return None
    result=deepcopy(data)
    trace=result["controller"]
    if trace.get("modified") is not False or trace.get("diagnostic_only"):
        return None
    if (not calibration.get("installation") or calibration["installation"]!=trace.get("installation")
            or calibration.get("reset")!=trace.get("scene_sha256") or not calibration.get("reset")):
        return None
    expected=set(calibration.get("colliders",()))
    groups=set(calibration.get("avatar_groups",()))
    if not expected or not groups or not trace["frames"]:
        return None
    if trace["action"] in {"putin","putback"}:
        pair=calibration.get("payload")
        if (not pair or pair.get("pair")!=[trace["subject"],trace["destination"]]
                or not pair.get("materials") or pair["materials"]!=result.get("materials")
                or not pair.get("rating_id") or pair["rating_id"]!=result.get("rating_id")):
            return None
        for field in ("mass_kg","static_friction","dynamic_friction","restitution"):
            limits=pair.get(field)
            if not limits or not within(result.get(field),limits) or limits[0]<0:
                return None
        if result["mass_kg"]<=0 or result["restitution"]>1:
            return None
        if not all(len(pair.get(k,()))==3 and len(result.get(k,()))==3 and
                   all(within(v,limit) for v,limit in zip(result[k],pair[k]))
                   for k in ("inertia_kg_m2","center_m")):
            return None
        if min(result["inertia_kg_m2"])<=0:
            return None
    for frame in trace["frames"]:
        samples=frame.get("collider_states",{})
        avatar=frame.get("avatar_distances_m",{})
        if (set(samples)!=expected or set(avatar)!=groups or frame.get("late_sampled") is not True
                or frame.get("fixed_sampled") is not True or frame.get("unknown_pairs")!=0):
            return None
        gaps=[frame.get("gap_m"),*avatar.values()]
        for key,sample in samples.items():
            state=sample.get("state")
            if state=="empty" and sample.get("null_mesh") is True and sample.get("zero_bounds") is True:
                continue
            if state=="inactive" and sample.get("inactive_for_interval") is True:
                continue
            if state not in {"active","carried"} or sample.get("sampled") is not True:
                return None
            if state=="carried" and sample.get("shadow_verified") is not True:
                return None
            gaps.append(sample.get("forbidden_gap_m"))
        if any(type(x) not in (float,int) or not math.isfinite(x) for x in gaps):
            return None
        frame["gap_m"]=min(gaps)
    return result
