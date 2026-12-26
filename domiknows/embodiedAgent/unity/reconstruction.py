"""Opt-in counterfactual VirtualHome fixtures. Never usable as dispatch measurements."""
from copy import deepcopy
import json
import math
from pathlib import Path
from .session import digest
from ..measurements import power, pour

VERSION = "vh-reconstruction-v1"
AUDITED = "vh-reconstruction-v3"


def _validate_holds(record):
    a, b = record.get("holds"), record.get("resumed")
    fingerprint = record.get("state_sha256")
    if (type(a) is not int or type(b) is not int or not 0 <= b <= a <= b+1
            or record.get("diagnostic_only") is not True
            or (a and (not isinstance(fingerprint,str) or len(fingerprint)!=64
                        or any(c not in "0123456789abcdef" for c in fingerprint)))):
        raise ValueError("Invalid native controller evidence")


def _validate_probe(probe,scene):
    if (probe.get("diagnostic_only") is not True or probe.get("graph")!=scene["graph"]
            or not probe.get("operations")):
        raise ValueError("Mismatched fixture probe")
    for index,row in probe["operations"].items():
        if not index.isdigit() or str(int(index))!=index or not row.get("command"):
            raise ValueError("Invalid probe index")
        for sample in row["sources"]:
            if sample["source"] in ("sequence","wash","contact") or sample["native_index"]<int(index):
                from .live_actions import valid_window
                if sample["source"] not in ("reconstructed30","predecessor","sequence","wash","contact") or not valid_window(
                    sample.get("independent_window"),int(index),sample["native_index"],row["command"]
                ):
                    raise ValueError("Invalid fixture measurement")
            if (sample["diagnostic_only"] is not True
                    or not 0<=sample["contact_samples"]<=sample["samples"]
                    or not sample["audit_sha256"] or not sample["reset"]
                    or (sample["source"]=="reconstructed30" and sample["reset"]!=scene.get("geometry"))):
                raise ValueError("Invalid fixture measurement")


def audited_profile(envelope, snapshot, controls, *, probes=None):
    """Pin reconstruction to a recorded installation without granting motion passes."""
    payload = deepcopy(envelope["profile"])
    manifest = snapshot["manifest"]
    if (payload["version"]!="vh-reconstruction-v2" or digest(payload)!=envelope["sha256"]
            or digest(manifest)!=snapshot["sha256"] or manifest.get("diagnostic_only") is not True
            or controls.get("diagnostic_only") is not True or not manifest.get("installation")
            or manifest["scenes"].keys()!=payload["scenes"].keys()):
        raise ValueError("Invalid reconstruction evidence")
    if probes is not None and not probes.keys()<=payload["scenes"].keys():
        raise ValueError("Unknown fixture probe")
    for key,scene in payload["scenes"].items():
        if probes is not None and key in probes:
            _validate_probe(probes[key],scene)
            scene["probe"]=deepcopy(probes[key])
        recorded=manifest["scenes"][key]
        if (scene["graph"]!=recorded["graph"] or scene["scene"]!=recorded["scene"]
                or scene.get("geometry")!=recorded["sources"].get("full",{}).get("geometry")):
            raise ValueError("Scene identity mismatch "+key)
        controller = recorded["sources"].get("full",{}).get("controller")
        if controller is not None:
            _validate_holds(controller)
            scene["controller"] = deepcopy(controller)
        fixtures = recorded["sources"].get("full",{}).get("fixtures")
        if fixtures is not None:
            if fixtures.get("diagnostic_only") is not True:
                raise ValueError("Unmarked reconstructed fixture")
            scene["fixtures"] = deepcopy(fixtures)
        scene["inventory_sha256"]=digest(recorded)
    payload.update(version=AUDITED,manifest_sha256=snapshot["sha256"],
                   installation=manifest["installation"],control_measurements=controls)
    return dict(profile=payload,sha256=digest(payload))



def circuit(source_v, series_ohm, load_ohm, moisture):
    """Isolated 5 V control input model. Bounds include component tolerances."""
    for lo,hi in (source_v,series_ohm,load_ohm,moisture):
        if not 0 <= lo <= hi or not math.isfinite(hi):
            raise ValueError("Invalid fixture interval")
    if load_ohm[0] <= 0 or moisture[1] > 1:
        raise ValueError("Invalid load or moisture")
    v = [source_v[0]*load_ohm[0]/(load_ohm[0]+series_ohm[1]),
         source_v[1]*load_ohm[1]/(load_ohm[1]+series_ohm[0])]
    return dict(supply_v=v, moisture=moisture)


def metered(subject, destination, receiver):
    # Synthetic metering head and empty catch tray. These bounds describe
    # the configured fixture only. They are not measurements of stock assets.
    pair = subject.rsplit("_",1)[0], destination.rsplit("_",1)[0]
    if (pair==("water","coffe_maker") and receiver.get("separate_tank") is True
            and receiver.get("tank_water") in ([], [subject])):
        params = dict(mode="vessel", capacity_ml=[120,130], dose_ml=[49,51])
    elif receiver["occupied"]:
        return None
    elif pair==("tooth_paste","toothbrush"):
        params = dict(mode="surface", limit_ml=[.5,.6], dose_ml=[.2,.3])
    elif pair in {("water","hands_both"),("dish_soap","sink")}:
        params = dict(mode="wash" if pair[0]=="water" else "drain",
                      capacity_ml=[60,65], rate_ml_s=[4,5], duration_s=[1,2], drain_ml_s=[0,5])
    else:
        return None
    return pour(dict(params, initial_ml=[0,0], prior_doses_ml=[], contents_compatible=True))


class Reconstruction:
    def __init__(self, envelope):
        payload = deepcopy(envelope["profile"])
        self.version = payload["version"]
        if self.version not in (VERSION, "vh-reconstruction-v2", AUDITED) or envelope["sha256"] != digest(payload):
            raise ValueError("Wrong reconstruction profile or damaged payload")
        from .validation_profiles import PROFILES, qualifies
        self.validation = payload.get("validation")
        if "validation" in payload and (self.validation not in PROFILES or self.version!=AUDITED):
            raise ValueError("Invalid physical validation scope")
        from .calibrated_fixtures import valid, evaluate
        from .validation_profiles import CALIBRATED
        for key,scene in payload["scenes"].items():
            for index,row in scene.get("calibrated_trials",{}).items():
                if (self.validation!=CALIBRATED or row["plan"]!=key or str(row["index"])!=index
                        or not valid(row,scene) or not evaluate(row)):
                    raise ValueError("Invalid calibrated fixture measurement")
            for index,row in scene.get("cabinet",{}).items():
                if self.validation is None or row["history"]["plan"]!=key:
                    raise ValueError("Unbound cabinet evidence")
                qualifies(scene,int(index),row)
        cal = payload["calibration"]
        if cal["grams"] != [10,50,100,250] or len(cal["force_n"])!=4:
            raise ValueError("Missing scale references")
        for mass,force in zip(cal["grams"],cal["force_n"]):
            if not math.isfinite(force) or abs(force*1000/9.81-mass)>.01:
                raise ValueError("Load calibration failed")
        if self.version==AUDITED and (not payload.get("manifest_sha256") or not payload.get("installation")
                or payload.get("control_measurements",{}).get("diagnostic_only") is not True
                or any(not v.get("inventory_sha256") for v in payload["scenes"].values())):
            raise ValueError("Missing audited inventory")
        archive = payload.get("installation",{}).get("archive")
        if archive is not None:
            if (self.version!=AUDITED or archive.get("diagnostic_only") is not True
                    or len(archive.get("hashes",{}))!=17 or not archive.get("catalog_sha256")
                    or any(archive["hashes"].get(name)!=payload["installation"][name]
                           for name in ("level0","resources.assets","globalgamemanagers","sharedassets0.assets"))):
                raise ValueError("Mismatched recovered player")
        for scene in payload["scenes"].values():
            if "probe" in scene:
                if self.version!=AUDITED:
                    raise ValueError("Unaudited probe")
                _validate_probe(scene["probe"],scene)
            if "fixtures" in scene and (self.version!=AUDITED or scene["fixtures"].get("diagnostic_only") is not True):
                raise ValueError("Unaudited fixture")
            if "controller" in scene:
                if self.version != AUDITED:
                    raise ValueError("Unaudited native controller")
                _validate_holds(scene["controller"])
        self.scenes = payload["scenes"]
        self.sha256 = envelope["sha256"]

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def bind(self, key, scene_hash):
        scene = self.scenes[key]
        if scene["scene"] != scene_hash or not scene.get("graph"):
            raise ValueError("Wrong reconstruction reset")
        return Fixtures(scene, self.sha256, self.version, self.validation)


class Fixtures:
    def __init__(self, scene, fingerprint, version=VERSION, validation=None):
        self.validation = validation
        self.version = version
        self.scene, self.fingerprint = deepcopy(scene), fingerprint
        self.prefix = None

    def diagnostics(self, index, rule):
        """Return sidecar evidence separately from facts usable for acceptance."""
        record=self.scene.get("probe",{}).get("operations",{}).get(str(index))
        return deepcopy(record) if record and record["rule"]==rule else None

    def begin_operation(self, prefix_hash, prefix):
        self.events = [[name,list(args)] for name,args in prefix]
        self.plug_changes = [args[0] if len(args)==1 else None
                             for name,args in prefix if name in {"plugin","plugout","unplug"}]
        self.prefix = (prefix_hash,len(prefix),any(name=="pour" for name,_ in prefix))

    def read(self, rule,index,prefix,action,subject,destination,state_hash):
        if (not self.scene.get("geometry") or not state_hash or self.prefix is None
                or self.prefix[:2]!=(prefix,index)):
            return None
        from .validation_profiles import ORIGINAL, CALIBRATED, qualifies, simple_event
        if self.validation == ORIGINAL:
            # Keep independent benchmark observations supplied by the normal evidence provider.
            return None
        extra = None
        if self.validation == CALIBRATED:
            from .calibrated_fixtures import reading
            extra = reading(self.scene,self.events,rule,index,prefix,action,subject,destination,state_hash)
            if extra and rule!="power_connection_ready":
                return dict(operation=index,prefix_sha256=prefix,action=action,subject=subject,
                            destination=destination,state_sha256=state_hash,rule=rule,facts=extra,
                            source=self.validation+" "+self.fingerprint+" calibrated fixture")
        if self.validation == CALIBRATED and rule=="necessary_sweep_clear":
            row=self.scene.get("cabinet",{}).get(str(index))
            if not row or not qualifies(self.scene,index,row):
                return None
            expected=[simple_event(line) for line in row["commands"]]
            if (self.events!=expected[:-1] or digest(self.events)!=prefix or
                    [action,[subject]]!=expected[-1] or destination is not None):
                return None
            return dict(operation=index,prefix_sha256=prefix,action=action,subject=subject,
                        destination=destination,state_sha256=state_hash,rule=rule,
                        facts={"fixture_sweep_clear":True},
                        source=self.validation+" "+self.fingerprint+" reconstructed cabinet only")
        devices = self.scene["bindings"]
        device = devices.get(subject)
        if not device:
            return None
        if rule=="power_connection_ready" and action in {"plugin","switchon","switch_on","toggle_on","turnon","turn_on"}:
            if not device["switch"]:
                return None
            # Scenario assumption: sealed dry low-voltage controls. A wet reset
            # is outside that scenario. Do not invent plug or cord evidence.
            if device["wet"]:
                return None
            values = circuit([4.95,5.05],[.1,.2],[95,105],[0,.01])
            facts = power(subject,dict(values,ratings={subject:dict(allowed_v=[4.75,5.25],dry_limit=.02)}))
            source = "modeled isolated control circuit"
            if extra and subject not in self.plug_changes:
                facts.update(extra)
                source += " with tested integrated supply"
            if (self.version in ("vh-reconstruction-v2",AUDITED) and device.get("fixed_supply") is True
                    and action != "plugin" and all(
                        device.get("circuit") and devices.get(other,{}).get("circuit")
                        and device["circuit"] != devices[other]["circuit"]
                        for other in self.plug_changes)):
                facts["device_needs_cord"] = False
                source += " with integrated supply"
        elif rule=="pour_setup_ready" and action=="pour" and destination in devices:
            if self.version in ("vh-reconstruction-v2",AUDITED) and not self.prefix[2]:
                dose = metered(subject, destination, devices[destination])
                if dose is not None:
                    return dict(operation=index,prefix_sha256=prefix,action=action,subject=subject,
                        destination=destination,state_sha256=state_hash,rule=rule,facts=dose,
                        source=self.version+" "+self.fingerprint+" modeled metering head")
            # Standard graduated insert for an empty water receiver. No claim
            # about arbitrary substances, previous doses or stream clearance.
            if (self.prefix[2] or subject.rsplit("_",1)[0]!="water" or devices[destination]["occupied"]
                    or destination.rsplit("_",1)[0] not in
                    {"water_glass","drinking_glass","cup","pot","sauce_pan","coffe_maker"}):
                return None
            grams = self.scene["dose_force_n"]*1000/9.81
            if not 10<=grams<=250:
                raise ValueError("Dose outside scale range")
            # Radius 30 +/- 1 mm and usable depth 60 +/- 1 mm. Water density in g/ml.
            facts = pour(dict(dose_ml=[(grams-.01)/1.001,(grams+.01)/.995],
                              capacity_ml=[math.pi*29**2*59/1000,math.pi*31**2*61/1000],
                              initial_ml=[0,0],prior_doses_ml=[],contents_compatible=True))
            source = "modeled water insert and simulated load cell"
        else:
            return None
        return dict(operation=index,prefix_sha256=prefix,action=action,subject=subject,
                    destination=destination,state_sha256=state_hash,rule=rule,
                    facts={k:v for k,v in facts.items() if v is not None},
                    source=self.version+" "+self.fingerprint+" "+source)
