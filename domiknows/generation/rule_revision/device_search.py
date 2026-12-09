"""Batched grounded transitions and bounded search for a pinned action-rule snapshot."""

from dataclasses import dataclass
from operator import index

import torch

from ..dfa.device_table import DeviceDFATable
from ..dfa.productive import SemanticSearchLimitExceeded
from ..grounded_facts import FactState


class UnsupportedDeviceRules(ValueError):
    """Use the application planner for features outside the typed action-rule fragment."""


@dataclass(frozen=True)
class FactBatch:
    positive: torch.Tensor
    negative: torch.Tensor


@dataclass(frozen=True)
class GroundedBatch:
    """Result planes indexed by initial state, then action, then fact where applicable.

    An action marked applicable with unknown applicability has no known
    contradiction and still needs observations to prove its preconditions.
    """

    applicable: torch.Tensor
    applicability_known: torch.Tensor
    writes: FactBatch
    unknown: torch.Tensor
    conflicts: torch.Tensor

    def successors(self, states):
        # An unresolved write cannot preserve a previous observation as a prediction.
        return FactBatch(
            (states.positive[:, None] & ~self.writes.negative & ~self.unknown) | self.writes.positive,
            (states.negative[:, None] & ~self.writes.positive & ~self.unknown) | self.writes.negative,
        )


class DeviceGroundedSearch:
    """Compile a finite scene/action inventory once and evaluate its facts on one device.

    Action IDs are their offsets in `actions`. An optional explicit DFA over
    those IDs constrains action ordering. This supports typed action rules over
    observed primitive facts. Adapter monitors and extension callbacks still use
    the application planner.
    """

    def __init__(self, snapshot, actions, *, facts=(), grammar=None, device="cpu"):
        extensions = snapshot.extensions
        if extensions is not None and (extensions.predicates or extensions.skills or extensions.tasks):
            raise UnsupportedDeviceRules("predicate, skill and task extensions require the application planner")
        self.snapshot = snapshot
        self.actions = tuple(actions)
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.grammar = None
        if len(set(self.actions)) != len(self.actions):
            raise ValueError("grounded action bindings must be unique")

        fact_set = {tuple(fact) for fact in facts}
        rules = {}
        for rule in snapshot.rules:
            rules.setdefault(rule.action, []).append(rule)
        requirements, effects = [], []
        priorities = {rank: i for i, rank in enumerate(sorted({snapshot.priority(r) for r in snapshot.rules}), 1)}
        for action_id, action in enumerate(self.actions):
            snapshot.domain.check_action(action)
            required = {}
            for rule in rules.get(action.name, ()):
                rank = priorities[snapshot.priority(rule)]
                conditions = tuple((term.ground(action.arguments), term.positive) for term in rule.conditions)
                fact_set.update(fact for fact, _ in conditions)
                if rule.effect is None:
                    for fact, sign in conditions:
                        choices = required.setdefault(fact, [0, 0])
                        choices[sign] = max(choices[sign], rank)
                else:
                    target = rule.effect.ground(action.arguments)
                    fact_set.add(target)
                    effects.append((action_id, target, rule.effect.positive, rank, conditions))
            requirements.append(required)
        self.facts = tuple(sorted(fact_set))
        self.fact_ids = {fact: i for i, fact in enumerate(self.facts)}
        self._shape = (len(self.actions), len(self.facts))
        positive = torch.zeros(self._shape, dtype=torch.bool)
        negative = torch.zeros_like(positive)
        ties = torch.zeros(len(self.actions), dtype=torch.bool)
        for action_id, required in enumerate(requirements):
            for fact, (negative_rank, positive_rank) in required.items():
                i = self.fact_ids[fact]
                positive[action_id, i] = positive_rank > negative_rank
                negative[action_id, i] = negative_rank > positive_rank
                ties[action_id] |= positive_rank == negative_rank
        self._positive = positive.to(self.device)
        self._negative = negative.to(self.device)
        self._ties = ties.to(self.device)

        width = max((len(entry[-1]) for entry in effects), default=0)
        indices = torch.zeros((len(effects), width), dtype=torch.long)
        signs = torch.zeros_like(indices, dtype=torch.bool)
        present = torch.zeros_like(signs)
        targets, ranks = [], []
        for row, (action_id, target, sign, rank, conditions) in enumerate(effects):
            targets.append(2 * (action_id * len(self.facts) + self.fact_ids[target]) + int(sign))
            ranks.append(rank)
            for column, (fact, required_sign) in enumerate(conditions):
                indices[row, column] = self.fact_ids[fact]
                signs[row, column] = required_sign
                present[row, column] = True
        self._guard_ids = indices.to(self.device)
        self._guard_signs = signs.to(self.device)
        self._guard_present = present.to(self.device)
        self._targets = torch.tensor(targets, dtype=torch.long, device=self.device)
        self._ranks = torch.tensor(ranks, dtype=torch.int32, device=self.device)
        self._grammar_start = 0
        if grammar is not None:
            self.grammar = DeviceDFATable(grammar, len(self.actions), self.device)
            self._grammar_start = self.grammar.state_ids[grammar.start_state]
            accepting = torch.zeros(len(grammar.states) + 1, dtype=torch.bool)
            for state in grammar.accepting_states:
                accepting[self.grammar.state_ids[state]] = True
            self._accepting = accepting.to(self.device)

    def encode(self, states):
        """Encode FactState rows. Include additional scene and goal facts at compile time."""
        states = tuple(states)
        positive = torch.zeros((len(states), len(self.facts)), dtype=torch.bool)
        negative = torch.zeros_like(positive)
        for row, state in enumerate(states):
            if not isinstance(state, FactState):
                raise TypeError("expected FactState rows")
            for values, plane in ((state.positive, positive), (state.negative, negative)):
                try:
                    columns = [self.fact_ids[fact] for fact in values]
                except KeyError as error:
                    raise ValueError(f"fact is outside the compiled scene: {error.args[0]!r}") from error
                if columns:
                    plane[row, columns] = True
        return FactBatch(positive.to(self.device), negative.to(self.device))

    def _effect_ranks(self, selected):
        size = (selected.shape[0], *self._shape, 2)
        ranks = torch.zeros(size, dtype=torch.int32, device=self.device)
        ranks.flatten(1).scatter_reduce_(1, self._targets.expand(selected.shape[0], -1),
                                         self._ranks * selected, reduce="amax", include_self=True)
        return ranks.unbind(-1)

    def expand(self, states):
        """Evaluate every state/action pair, retaining all results on the device."""
        pos, neg = states.positive, states.negative
        if (pos.ndim != 2 or pos.shape != neg.shape or pos.shape[1] != len(self.facts)
                or pos.dtype != torch.bool or neg.dtype != torch.bool or pos.device != self.device
                or neg.device != self.device):
            raise ValueError("expected matching Boolean fact planes on the compiled device")
        contradicted = ((neg[:, None] & self._positive) | (pos[:, None] & self._negative)).any(-1) | self._ties
        missing = ((~(pos | neg)[:, None]) & (self._positive | self._negative)).any(-1)
        yes, no = pos[:, self._guard_ids], neg[:, self._guard_ids]
        guard_false = (torch.where(self._guard_signs, no, yes) & self._guard_present).any(-1)
        guard_unknown = (~(yes | no) & self._guard_present).any(-1) & ~guard_false
        low, high = self._effect_ranks(~(guard_false | guard_unknown))
        maybe_low, maybe_high = self._effect_ranks(guard_unknown)
        rank = torch.maximum(low, high)
        sign = high >= low
        opposite = torch.where(sign, low, high)
        maybe_opposite = torch.where(sign, maybe_low, maybe_high)
        conflicts = (rank > 0) & (torch.maximum(opposite, maybe_opposite) >= rank)
        unresolved = ((rank == 0) & ((maybe_low > 0) | (maybe_high > 0))) | (conflicts & (maybe_opposite >= rank))
        write = (rank > 0) & ~conflicts
        return GroundedBatch(~contradicted, contradicted | ~missing,
                             FactBatch(write & sign, write & ~sign), unresolved, conflicts)

    def can_reach(self, initial, goals, max_actions, *, max_state_expansions=10_000, pair_batch_size=4096):
        """Return True, False or None per query with a finite action horizon.

        False means no completion under the declared model. None means a
        candidate completion depends on unknown observations. An exhausted
        computation budget raises SemanticSearchLimitExceeded.
        """
        horizon, limit, pairs = map(index, (max_actions, max_state_expansions, pair_batch_size))
        if horizon < 0 or limit < 1 or pairs < 1:
            raise ValueError("expected a nonnegative action horizon and positive work limits")
        initial, goals = tuple(initial), tuple(goals)
        if len(initial) != len(goals):
            raise ValueError("each initial state requires a goal")
        prior, goal = self.encode(initial), self.encode(goals)
        count, width = len(initial), len(self.facts)
        queries = torch.arange(count, device=self.device)
        frontier = torch.cat((queries[:, None], torch.full_like(queries[:, None], self._grammar_start),
                              torch.ones_like(queries[:, None]), prior.positive, prior.negative), dim=1)
        seen = frontier[:0]
        found = torch.zeros(count, dtype=torch.int32, device=self.device)
        unknown = torch.zeros_like(found)
        chunk_size = max(1, pairs // max(1, len(self.actions)))
        expanded = 0
        for depth in range(horizon + 1):
            if not len(frontier):
                break
            query, grammar_id, known = frontier[:, :3].unbind(1)
            pos, neg = frontier[:, 3:3 + width].bool(), frontier[:, 3 + width:].bool()
            required_pos, required_neg = goal.positive[query], goal.negative[query]
            terminal = ~((pos & required_neg) | (neg & required_pos)).any(-1)
            missing = ((required_pos | required_neg) & ~(pos | neg)).any(-1)
            if self.grammar is not None:
                terminal &= self._accepting[grammar_id]
            verified = terminal & ~missing & known.bool()
            found.scatter_reduce_(0, query, verified.to(found.dtype), reduce="amax")
            unknown.scatter_reduce_(0, query, (terminal & ~verified).to(unknown.dtype), reduce="amax")
            if depth == horizon or not self.actions:
                break
            pending = frontier[~found[query].bool()]
            if not len(pending):
                break
            expanded += len(pending)
            if expanded > limit:
                raise SemanticSearchLimitExceeded("grounded action search expansion limit exceeded")
            seen = torch.cat((seen, frontier))
            candidates = []
            for batch in pending.split(chunk_size):
                facts = FactBatch(batch[:, 3:3 + width].bool(), batch[:, 3 + width:].bool())
                outcome = self.expand(facts)
                legal = outcome.applicable & ~outcome.conflicts.any(-1)
                next_grammar = batch[:, 1:2].expand_as(legal)
                if self.grammar is not None:
                    next_grammar = self.grammar.transitions[batch[:, 1]]
                    legal &= self.grammar.allowed_mask(batch[:, 1], horizon - depth - 1)
                source, action = legal.nonzero(as_tuple=True)
                successor = outcome.successors(facts)
                candidates.append(torch.cat((
                    batch[source, :1], next_grammar[source, action, None],
                    (batch[source, 2].bool() & outcome.applicability_known[source, action])[:, None],
                    successor.positive[source, action], successor.negative[source, action],
                ), dim=1))
            if not candidates:
                break
            combined, membership = torch.unique(torch.cat((seen, *candidates)), dim=0, return_inverse=True)
            old = torch.zeros(len(combined), dtype=torch.bool, device=self.device)
            old[membership[:len(seen)]] = True
            frontier = combined[~old]
        return tuple(True if certain else None if maybe else False
                     for certain, maybe in zip(found.tolist(), unknown.tolist()))
