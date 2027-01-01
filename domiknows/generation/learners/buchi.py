"""Compact generation from a Büchi automaton over integer labels."""
from __future__ import annotations

import torch

from ..buchi import BuchiAutomaton
from ..dfa.core import DFA, product_dfa
from .common.base import CompactLabelGenerationHead


class BuchiGenerationHead(CompactLabelGenerationHead):
    """Learn label preferences subject to hard Büchi continuation constraints.

    With a fixed loop, completed outputs must accept that repeating tail.
    Otherwise outputs need only admit some accepting continuation.
    """

    def __init__(self, automaton: BuchiAutomaton, *, label_count: int,
                 label_to_token_id=None, loop=None):
        super().__init__(label_count=label_count, label_to_token_id=label_to_token_id)
        if not automaton.alphabet <= set(range(label_count)):
            raise ValueError("Büchi symbols must be compact label indices")
        for label in automaton.alphabet:
            self.token_id_for_label(label)
        if len(self._token_id_to_label) != sum(t is not None for t in self.label_to_token_id):
            raise ValueError("label token ids must be unique")
        self.automaton = automaton
        self.loop = None if loop is None else tuple(loop)
        prefix = automaton.to_prefix_dfa(loop=self.loop)
        self.prefix_dfa = DFA(prefix.states, frozenset(range(label_count)), prefix.transitions,
                              prefix.start_state, prefix.accepting_states)
        if not self.prefix_dfa.accepting_states:
            raise ValueError("Büchi automaton has no accepting continuation")
        self.label_logits = torch.nn.Parameter(torch.zeros(label_count))
        self._allowed = {state: self.prefix_dfa.allowed_tokens(state) for state in prefix.states}

    def generation_dfa(self, dfa: DFA | None = None) -> DFA:
        """Intersect before search so lookahead accounts for both constraints."""
        return self.prefix_dfa if dfa is None else product_dfa([dfa, self.prefix_dfa])

    def _logits(self, state):
        mask = torch.ones_like(self.label_logits, dtype=torch.bool)
        mask[list(self._allowed.get(state, ()))] = False
        return self.label_logits.masked_fill(mask, -torch.inf)

    def next_label_logits(self, input_ids, *, prompt_length=0):
        ids = torch.as_tensor(input_ids).reshape(-1).tolist()
        state = self.prefix_dfa.start_state
        for token in ids[prompt_length:]:
            state = self.prefix_dfa.step(state, self._token_id_to_label.get(token))
        return self._logits(state)

    def sequence_log_probs(self, target_labels, *, lengths=None, instruction_tokens=None):
        """Return [batch, time, labels] log probabilities with zero padding."""
        targets = torch.as_tensor(target_labels, dtype=torch.long)
        if targets.ndim == 1:
            targets = targets.unsqueeze(0)
        if targets.ndim != 2:
            raise ValueError("target_labels must be a sequence or batch of sequences")
        batch, steps = targets.shape
        sizes = [steps] * batch if lengths is None else torch.as_tensor(lengths).reshape(-1).tolist()
        if len(sizes) != batch or any(not 0 <= size <= steps for size in sizes):
            raise ValueError("invalid sequence lengths")
        result = self.label_logits.new_zeros(batch, steps, self.label_count)
        for i, (row, size) in enumerate(zip(targets.tolist(), sizes)):
            state = self.prefix_dfa.start_state
            for j, label in enumerate(row[:size]):
                # After rejection or a terminal state no distribution exists.
                if not self._allowed.get(state):
                    result[i, j:size] = -torch.inf
                    break
                result[i, j] = self._logits(state).log_softmax(-1)
                state = self.prefix_dfa.step(state, label)
        return result
