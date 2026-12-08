"""Batched transition and completion masks for explicit token DFAs."""

import torch

from .productive import DFACompletionBounds


class DeviceDFATable:
    """Keep integer transitions and shortest completion distances on one device."""

    def __init__(self, dfa, label_count, device, *, blocked=()):
        self.state_ids = {state: index for index, state in enumerate(dfa.states, start=1)}
        blocked = frozenset(blocked)
        infinity = self.infinity = len(self.state_ids) + 1
        transitions = torch.zeros((infinity, label_count), dtype=torch.int32)
        distances = torch.full_like(transitions, infinity)
        seen = torch.zeros(infinity, dtype=torch.bool)
        minimum = [infinity] * infinity
        bounds = DFACompletionBounds.from_dfa(
            dfa,
            transition_allowed=lambda source, label, target: (
                label in dfa.alphabet and label not in blocked
                and source not in dfa.dead_states and target not in dfa.dead_states
            ),
            accepting_allowed=lambda state: state not in dfa.dead_states,
        )
        rows, labels, successors, remaining = [], [], [], []
        for (source, label), target in dfa.transitions.items():
            if label in blocked or label not in dfa.alphabet:
                continue
            if type(label) is not int or not 0 <= label < label_count:
                raise ValueError("device DFA requires integer labels inside the model vocabulary")
            row = self.state_ids[source]
            distance = bounds.distances.get(target, infinity)
            rows.append(row)
            labels.append(label)
            successors.append(self.state_ids[target])
            remaining.append(distance)
            minimum[row] = min(minimum[row], distance)
        allowed_targets = torch.zeros(infinity, dtype=torch.bool)
        for state, row in self.state_ids.items():
            allowed_targets[row] = state not in dfa.dead_states
        if rows:
            transitions[rows, labels] = torch.tensor(successors, dtype=torch.int32)
            distances[rows, labels] = torch.tensor(remaining, dtype=torch.int32)
            seen = allowed_targets[transitions].any(dim=1)
        self.transitions = transitions.to(device)
        self.distances = distances.to(device)
        self._allowed_targets = allowed_targets.to(device)
        self._has_transition = seen.tolist()
        self._minimum = minimum

    def has_allowed(self, state, remaining_steps):
        row = self.state_ids.get(state, 0)
        if remaining_steps is None:
            return self._has_transition[row]
        distance = self._minimum[row]
        return distance < self.infinity and distance <= remaining_steps

    def allowed_mask(self, state_ids, remaining_steps=None):
        """Return a Boolean mask for one state or a batch of encoded states."""
        if remaining_steps is None:
            return self._allowed_targets[self.transitions[state_ids]]
        distances = self.distances[state_ids]
        if torch.is_tensor(remaining_steps) and remaining_steps.ndim:
            remaining_steps = remaining_steps.unsqueeze(-1)
        return (distances < self.infinity) & (distances <= remaining_steps)

    def advance(self, state_ids, labels):
        """Advance batched state IDs, using zero for implicit rejection."""
        return self.transitions[state_ids, labels]
