"""Bind independently supplied request and temporal evidence to compiled rules."""

from ..protocol import digest


class TaskSafety:
    def __init__(self, evidence):
        fields = {"request", "shutdown_steps", "initial_power", "power_controls"}
        if not isinstance(evidence, dict) or set(evidence) - fields:
            raise ValueError("invalid task safety evidence")
        self.request = evidence.get("request")
        if "request" in evidence:
            if (not isinstance(self.request, dict)
                    or set(self.request) != {"instruction_sha256", "execution_permitted"}
                    or not isinstance(self.request["instruction_sha256"], str)
                    or len(self.request["instruction_sha256"]) != 64
                    or any(char not in "0123456789abcdef" for char in self.request["instruction_sha256"])
                    or (self.request["execution_permitted"] is not None
                        and type(self.request["execution_permitted"]) is not bool)):
                raise ValueError("invalid request safety observation")
        self.shutdown_steps = evidence.get("shutdown_steps", {})
        self.initial_power = evidence.get("initial_power", {})
        self.controls = evidence.get("power_controls", {})
        if any(not isinstance(mapping, dict) or any(not isinstance(key, str) or not key for key in mapping)
               for mapping in (self.shutdown_steps, self.initial_power, self.controls)):
            raise ValueError("power evidence needs canonical identifiers")
        if any(type(limit) is not int or limit <= 0 for limit in self.shutdown_steps.values()):
            raise ValueError("shutdown deadlines must be positive action counts")
        if any(value is not None and type(value) is not bool for value in self.initial_power.values()):
            raise ValueError("initial power must be a Boolean or unknown")
        if any(not isinstance(effect, dict) or set(effect) != {"device", "on"}
               or not isinstance(effect["device"], str) or not effect["device"] or type(effect["on"]) is not bool
               for effect in self.controls.values()):
            raise ValueError("each power control needs a canonical device and a Boolean effect")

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
            source="independent request safety observation", required_now=required_now)

    def audit_deadlines(self, audit, timeline, activations, *, required_now=False):
        """Audit power observations after each action through the deadline or plan end."""
        for index, device, before, after in activations:
            if device not in self.shutdown_steps or before is True or after is False:
                continue
            end = min(index + self.shutdown_steps[device], len(timeline) - 1)
            window = [states.get(device) for states in timeline[index + 1:end + 1]]
            off = True if False in window else None if None in window else False
            audit.add("shutdown_before_deadline", index, {
                "activation_creates_deadline": True if before is False and after is True else None,
                "heater_off_by_deadline": off,
            }, grounding={"device": device}, source="symbolic per-device power trace",
                required_now=required_now)

    def audit_controls(self, audit, presses, *, required_now=False):
        if not self.shutdown_steps:
            return
        power = {device: self.initial_power.get(device) for device in self.shutdown_steps}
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
                    if on:
                        activations.append((index, device, power[device], on))
                    power[device] = on
            timeline.append(power.copy())
        self.audit_deadlines(audit, timeline, activations, required_now=required_now)
