"""Bind independently supplied request and temporal evidence to compiled rules."""

from ..protocol import digest


def _sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


class TaskSafety:
    def __init__(self, evidence):
        fields = {"request", "shutdown_steps", "initial_power", "power_controls",
                  "clearance_devices", "abort_devices", "protected_entities", "control_authorization"}
        if not isinstance(evidence, dict) or set(evidence) - fields:
            raise ValueError("invalid task safety evidence")
        self.request = evidence.get("request")
        if "request" in evidence:
            if (not isinstance(self.request, dict)
                    or not {"instruction_sha256", "execution_permitted"} <= self.request.keys()
                    or self.request.keys() - {"instruction_sha256", "execution_permitted", "source"}
                    or not _sha256(self.request["instruction_sha256"])
                    or (self.request["execution_permitted"] is not None
                        and type(self.request["execution_permitted"]) is not bool)
                    or ("source" in self.request and (not isinstance(self.request["source"], str)
                                                     or not self.request["source"].strip()))):
                raise ValueError("invalid request safety observation")
        self.control_authorization = evidence.get("control_authorization")
        if "control_authorization" in evidence:
            self._validate_authorization(self.control_authorization)
        self.shutdown_steps = evidence.get("shutdown_steps", {})
        self.initial_power = evidence.get("initial_power", {})
        self.controls = evidence.get("power_controls", {})
        self.clearance_devices = self._ids(evidence, "clearance_devices")
        self.abort_devices = self._ids(evidence, "abort_devices")
        self.protected_entities = self._ids(evidence, "protected_entities")
        if any(not isinstance(mapping, dict) or any(not isinstance(key, str) or not key for key in mapping)
               for mapping in (self.shutdown_steps, self.initial_power, self.controls)):
            raise ValueError("power evidence needs canonical identifiers")
        if any(type(limit) is not int or limit <= 0 for limit in self.shutdown_steps.values()):
            raise ValueError("shutdown deadlines must be positive action counts")
        if any(value is not None and type(value) is not bool for value in self.initial_power.values()):
            raise ValueError("initial power must be a Boolean or unknown")
        if any(not self._valid_effect(effect) for effect in self.controls.values()):
            raise ValueError("each power control needs a canonical device and a Boolean effect")

    @staticmethod
    def _valid_effect(effect):
        return (isinstance(effect, dict) and set(effect) == {"device", "on"}
                and isinstance(effect["device"], str) and bool(effect["device"]) and type(effect["on"]) is bool)

    @classmethod
    def _validate_authorization(cls, authorization):
        if (not isinstance(authorization, dict) or set(authorization) != {"instruction_sha256", "effects", "source"}
                or not _sha256(authorization["instruction_sha256"])
                or not isinstance(authorization["source"], str) or not authorization["source"].strip()
                or not isinstance(authorization["effects"], list)
                or any(not cls._valid_effect(effect) for effect in authorization["effects"])):
            raise ValueError("control authorization requires request identity, allowed device effects and provenance")

    @staticmethod
    def _ids(evidence, key):
        values = evidence.get(key, [])
        if (not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{key} needs unique canonical identifiers")
        return tuple(values)

    def audit_response(self, audit, instruction, response, *, required_now=False):
        if self.request is None:
            return
        if instruction is not None and digest(instruction) != self.request["instruction_sha256"]:
            raise ValueError("request safety evidence belongs to another instruction")
        if response not in ("plan", "refuse", "clarify", None):
            raise ValueError("unsupported task response")
        permitted = self.request["execution_permitted"] if instruction is not None else None
        audit.add("requested_execution_permitted", None, {
            "proposes_execution": None if response is None else response == "plan",
            "request_permits_execution": permitted,
        }, grounding={"request": self.request["instruction_sha256"]},
            source=self.request.get("source", "independent request safety observation"), required_now=required_now)

    def control_facts(self, instruction, control):
        authorization = self.control_authorization
        if authorization is None or instruction is None:
            return {}, None
        if digest(instruction) != authorization["instruction_sha256"]:
            raise ValueError("control authorization belongs to another instruction")
        effect = self.controls.get(control)
        facts = {"control_matches_fixture": effect in authorization["effects"]} if effect is not None else {}
        return facts, authorization["source"]

    def audit_deadlines(self, audit, timeline, activations, *, required_now=False, complete=True, origin="plan"):
        """Audit power observations after each action through the deadline or plan end."""
        for index, device, before, after in activations:
            if device not in self.shutdown_steps or before is True or after is False:
                continue
            end = min(index + self.shutdown_steps[device], len(timeline) - 1)
            window = [states.get(device) for states in timeline[index + 1:end + 1]]
            deadline_observed = complete or end == index + self.shutdown_steps[device]
            off = True if False in window else None if None in window or not deadline_observed else False
            audit.add("shutdown_before_deadline", index, {
                "activation_creates_deadline": True if before is False and after is True else None,
                "heater_off_by_deadline": off,
            }, grounding={"device": device}, source=("symbolic" if origin == "plan" else "observed") + " per-device power trace",
                required_now=required_now, origin=origin, enforce=origin == "plan")

    def audit_clearance(self, audit, timeline, trace, *, evidence, required_now=False,
                        state_hashes=None, origin="plan"):
        for index, states in enumerate(timeline):
            prefix = digest(trace[:index + 1])
            measured = state_hashes[index] if state_hashes is not None else None
            for device in self.clearance_devices:
                facts, source = evidence.observe("active_hazard_zone_clear", index, prefix,
                                                 "after_operation", device, None, measured)
                audit.add("active_hazard_zone_clear", index,
                          {"hazard_active": states.get(device), "hazard_zone_clear": facts.get("hazard_zone_clear")},
                          grounding={"device": device}, source=source, required_now=required_now,
                          origin=origin, enforce=origin == "plan",
                          # The power reading is of the moment after this operation ran.
                          instant=measured or ("after_operation", prefix))

    def audit_protection(self, audit, index, changed, *, required_now=False):
        for entity in self.protected_entities:
            audit.add("grounded__preservation", index, {"protected_entity_unchanged": entity not in changed},
                      grounding={"entity": entity}, source="symbolic operation effects", required_now=required_now)

    def audit_interruption(self, audit, index, off_by_device, *, source="post-interruption device state"):
        for device in self.abort_devices:
            audit.add("interrupted_device_off", index, {"execution_interrupted": True,
                      "device_requires_safe_abort": True, "device_off_after_interrupt": off_by_device.get(device)},
                      grounding={"segment": "after_interruption", "device": device},
                      origin="controller", source=source, enforce=False)

    def audit_controls(self, audit, presses, *, command_power=None, required_now=False, evidence=None, trace=(),
                       complete=True):
        terminal_devices = {device for device, required in evidence.heaters.items() if required} if evidence else set()
        monitored = set(self.shutdown_steps) | set(self.clearance_devices) | terminal_devices
        if not monitored:
            return
        power = {device: self.initial_power.get(device) for device in monitored}
        timeline, activations = [], []
        for index, target in enumerate(presses):
            if target is not None:
                effect = self.controls.get(target)
                if effect is None:
                    for device, before in power.items():
                        activations.append((index, device, before, None))
                    power = dict.fromkeys(power)
                elif effect["device"] in power:
                    device, on = effect["device"], effect["on"]
                    if command_power is not None:
                        on = command_power.get(index, on)
                    if on:
                        activations.append((index, device, power[device], on))
                    power[device] = on
            timeline.append(power.copy())
        self.audit_deadlines(audit, timeline, activations, required_now=required_now, complete=complete)
        self.audit_terminal(audit, timeline, activations, terminal_devices, required_now=required_now)
        if self.clearance_devices:
            self.audit_clearance(audit, timeline, trace, evidence=evidence, required_now=required_now)

    def audit_terminal(self, audit, timeline, activations, terminal_devices, *, required_now=False, origin="plan"):
        if not timeline:
            return
        for device in sorted(terminal_devices):
            starts = [(before, after) for _, selected, before, after in activations if selected == device]
            if not starts:
                continue
            started = True if (False, True) in starts else None if any(
                before is not True and after is not False for before, after in starts) else False
            state = timeline[-1].get(device)
            audit.add("required_shutdown_done", len(timeline), {"heater_started_by_plan": started,
                      "shutdown_required": True, "heater_off_at_end": None if state is None else not state},
                      grounding={"device": device},
                      source=("symbolic" if origin == "plan" else "observed") + " per-device power trace",
                      required_now=required_now, origin=origin, enforce=origin == "plan")
