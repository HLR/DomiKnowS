"""Controller preflight on an exact, disposable Unity physics clone."""
from copy import deepcopy
from .alignment import verified_alignment


def run(client, manifest, calibration, request, constants):
    """Drive the authored mechanism. No interpolation or replay of an unrelated script."""
    action = request["action"]
    fixture = action in {"open","close"}
    spec = constants.get("fixture" if fixture else "placement")
    if not spec or not constants.get("motion"):
        return None
    limit = spec.get("max_ticks", 600)
    if type(limit) is not int or not 1<=limit<=10000:
        raise ValueError("Invalid controller deadline")
    if fixture and spec.get("subject")!=request["subject"]:
        raise ValueError("Wrong articulated fixture")
    if not fixture and spec.get("pair")!=[request["subject"],request["destination"]]:
        raise ValueError("Wrong placement objects")
    with client.clone_for_preflight(deepcopy(request)) as clone:
        if (clone.disposable is not True or clone.export_manifest()!=manifest
                or clone.binding()!=request or clone.modified is not False):
            raise ValueError("Unverified Unity preflight reset")
        if not clone.select_controller(action,deepcopy(spec)):
            return None
        try:
            frames = []
            for tick in range(limit+1):
                if tick:
                    clone.physics_step()
                sample = deepcopy(clone.read_controller())
                if (not sample or sample.get("tick")!=tick or sample.get("teleported") is not False
                        or sample.get("all_colliders") is not True
                        or sample.get("contacts_reviewed") is not True):
                    return None
                frames.append(sample)
                if tick and sample.get("completed") is True:
                    break
            else:
                return None
            data = deepcopy(clone.measurements())
            trace = data["controller"]
            if (trace.get("engine")!="unity" or trace.get("selected") is not True
                    or trace.get("phase")!="preflight" or trace.get("modified") is not False
                    or any(trace.get(k)!=v for k,v in request.items() if k!="rule")
                    or data.get("calibration_id")!=calibration["calibration_id"]):
                raise ValueError("Wrong selected Unity trajectory")
            trace.update(frames=frames,ticks=tick,completed=True,all_colliders=True,contacts_reviewed=True)
            if fixture and not verified_alignment(trace,spec):
                return None
            return data
        finally:
            clone.stop_controller()
