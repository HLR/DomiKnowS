"""Trusted Unity reset, controller and calibrated sensor adapter for EAI."""
from copy import deepcopy
from hashlib import sha256
import json

from ..virtualhome import UnityPreflight


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


class Session:
    def __init__(self, scene, entities, *, client, manifest, calibration=None):
        # IDs must survive a JSON round trip without collapsing distinct keys.
        rows = {str(k): v for k, v in manifest.items()}
        names = [row["entity"] for row in rows.values()]
        if (len(rows) != len(manifest) or any(not k.isdecimal() or str(int(k)) != k for k in rows)
                or len(names) != len(set(names)) or not set(entities).issubset(names)):
            raise ValueError("Incomplete or ambiguous original Unity inventory")
        self.probe = UnityPreflight(client, scene, rows, modified=False)
        self.names = frozenset(names)
        self.calibration = deepcopy(calibration)
        if calibration is not None and (calibration["scene_sha256"] != scene
                or calibration["manifest_sha256"] != digest(rows)
                or not calibration.get("calibration_id")):
            raise ValueError("Calibration does not match the Unity inventory")

    def __call__(self, request):
        if any(x and x not in self.names for x in (request["subject"], request["destination"])):
            raise ValueError("Unknown Unity object")
        if (request["action"] in {"open","close","putin","putback"}
                and request["rule"] in {"necessary_sweep_clear","transfer_compatible"}
                and callable(getattr(self.probe.client,"clone_for_preflight",None))):
            if self.calibration is None:
                return None
            from .preflight import run
            key = digest([request[x] for x in ("rule","action","subject","destination")])
            data = run(self.probe.client,self.probe.manifest,self.calibration,request,
                       self.calibration["instruments"].get(key,{}))
        else:
            data = self.probe(request)
        if data is None:
            return None
        if data.get("diagnostic_only") or "facts" in data:
            raise ValueError("Expected physical measurements")
        cal = self.calibration
        if cal is None:
            return None
        if data.get("calibration_id") != cal["calibration_id"]:
            raise ValueError("Uncalibrated Unity sensor")
        key = digest([request[x] for x in ("rule", "action", "subject", "destination")])
        constants = cal["instruments"].get(key)
        if constants is None:
            return None
        if constants.keys() & data.keys() or constants.keys() & {
                "controller", "binding", "modified", "facts", "diagnostic_only"}:
            raise ValueError("Invalid or conflicting Unity calibration")
        if "controller" in data:
            # Mounted links and released payloads need independently bound
            # calibration. An observed animation cannot supply these constants.
            expected = {"open":"fixture","close":"fixture","putback":"placement",
                        "putin":"placement"}.get(request["action"])
            if expected and (not constants.get(expected) or not constants.get("motion")):
                return None
            if expected == "fixture":
                from .alignment import verified_alignment
                if not verified_alignment(data["controller"], constants[expected]):
                    return None
            if expected:
                from .qualification import qualify
                data = qualify(data, constants.get("coverage"))
                if data is None:
                    return None
        from .calibration import convert
        return convert(data, {k:v for k,v in constants.items() if k!="coverage"})


def bind_unity(engine, scene, entities, instruments):
    if (engine != "unity" or instruments.get("modified") is not False
            or instruments.get("scene_sha256") != scene
            or set(instruments) - {"unity", "modified", "scene_sha256"}):
        raise ValueError("Unity requires a single original-scene evidence provider")
    return dict(instruments, preflight=Session(scene, entities, **instruments["unity"]))
