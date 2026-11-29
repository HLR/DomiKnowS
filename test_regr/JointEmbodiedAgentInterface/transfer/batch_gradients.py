"""Accumulate domain minibatch means before the existing two-domain PCGrad step."""
import math

import torch

from domiknows.program.gradient_manager import GradientConflictManager


class BatchGradientManager(GradientConflictManager):
    def record_scope_gradients(self, scope_name, loss, parameters=None, *, retain_graph=False):
        previous = self._recorded_gradients.get(scope_name)
        current = super().record_scope_gradients(scope_name, loss, parameters=parameters, retain_graph=retain_graph)
        if previous is not None:
            current = [right if left is None else left if right is None else left+right
                       for left, right in zip(previous, current)]
            self._recorded_gradients[scope_name] = current
        return current

    def merge_scaled_component(self, source, destination, factor):
        """Apply a trajectory-wide scale after its per-prefix gradients are captured."""
        previous = self._recorded_gradients.get(destination, [None] * len(self.parameters))
        vector = self._recorded_gradients.pop(source)
        self._recorded_gradients[destination] = [
            prior if value is None else value * factor if prior is None else prior.add(value, alpha=factor)
            for prior, value in zip(previous, vector, strict=True)
        ]

    def resolve_with_components(self, shared_parameters):
        """Measure raw and marginal post-PCGrad gradients for each loss component."""
        components = self._recorded_gradients
        groups = {}
        for name, vector in components.items():
            groups.setdefault(name.split("/", 1)[0], {})[name] = vector
        shared = {id(parameter) for parameter in shared_parameters}

        def summed(exclude=None):
            return {domain: [
                sum(present) if (present := [g for g in values if g is not None]) else None
                for values in zip(*(v for k, v in group.items() if k != exclude), strict=True)
            ] for domain, group in groups.items() if set(group) - {exclude}}

        def resolve(exclude=None):
            self._recorded_gradients = summed(exclude)
            try:
                return self.resolve_gradients(method="pcgrad")
            finally:
                self._recorded_gradients = components

        def norms(vector):
            sums = {}
            for parameter, gradient in zip(self.parameters, vector, strict=True):
                if gradient is not None:
                    key = (gradient.device, id(parameter) in shared)
                    sums.setdefault(key, []).append(gradient.float().norm().square())
            squared = {key: float(torch.stack(items).sum()) for key, items in sums.items()}
            return {"all": math.sqrt(sum(squared.values())),
                    "shared": math.sqrt(sum(value for (_, is_shared), value in squared.items() if is_shared))}

        full = resolve()
        measurements = {}
        for name, vector in components.items():
            without = resolve(name)
            if not without:
                without = [None] * len(full)
            difference = (a if b is None else -b if a is None else a - b
                          for a, b in zip(full, without, strict=True))
            measurements[name] = {"before_pcgrad": norms(vector), "marginal_after_pcgrad": norms(difference)}
        return full, {"components": measurements, "combined_before_clip": norms(full)}
