"""Goal-directed witness proposals. Only the bound policy can certify a suffix."""

from itertools import chain


class CompletionGuide:
    """Cache proven paths by full product state, including history and grammar position."""

    domain = "eai"

    def __init__(self, policy, vocabulary, propose):
        self.policy = policy
        self.name = vocabulary.token_for_label
        self.eos = vocabulary.eos_label
        self.propose = propose
        self.paths = {}

    def witness(self, state, budget):
        known = self.paths.get(state)
        if known is not None and len(known) <= budget:
            return known
        for path in self.propose(state):
            if len(path) > budget:
                continue
            current = state
            visited = []
            for label in path:
                visited.append(current)
                current = self.policy.step(current, label)
                if current is None:
                    break
            if current is None or not self.policy.is_accepting(current):
                continue
            for index, key in enumerate(visited):
                suffix = path[index:]
                if key not in self.paths or len(self.paths[key]) > len(suffix):
                    self.paths[key] = suffix
            return path
        return None

    def stalled(self, state):
        """Detect a completed no-op without conflating different temporal histories."""
        before = state.semantic
        if not before.pending or not before.args:
            return False
        after = self.policy.adapter.finish(before)
        return (
            after is not None
            and after.state.grounded == before.grounded
            and after.state.history == before.history
            and after.state.command_index == before.command_index
            and after.state.extra_entities == before.extra_entities
            and after.state.placed == before.placed
        )

    def stationary_choice(self, state, symbol, prefix=()):
        """Recognize a no-op before emitting it, including a one-argument action.

        Check a repeated action with its last argument in the current world.
        Changed objects and temporal progress are not blanket-banned.
        """
        child = self.policy.step(state, symbol)
        if child is None or child.semantic.ended:
            return False
        if child.semantic.args:
            return self.stalled(child)
        if not child.semantic.pending:
            return False
        # A previous choice is not evidence that the object is still a no-op.
        # Replay that pair from this state before changing its ranking.
        for index in range(len(prefix) - 2, -1, -1):
            if prefix[index] == symbol:
                previous = self.policy.step(child, prefix[index + 1])
                if previous is not None and self.stalled(previous):
                    return True
                break
        candidates = self.policy.base_dfa.allowed_tokens(child.grammar)
        if len(candidates) > 32:
            return False
        found = False
        for arg in candidates:
            following = self.policy.step(child, arg)
            if following is None:
                continue
            if not self.stalled(following):
                return False
            found = True
        return found

    def __call__(self, state):
        path = self.paths.get(state)
        if path is None:
            path = self.witness(state, 512)
        if not path:
            return None, "semantic mask"
        if self.stalled(state):
            return path[0], "unchanged world"
        return path[0], "verified goal progress"


class ManipulationGoals:
    """Translate grounded literals into candidate actions using the available vocabulary."""

    def __init__(self, vocabulary, literals):
        self.labels = {
            name: vocabulary.label_for_token(name) for name in vocabulary.tokens
        }
        self.eos = vocabulary.eos_label
        self.literals = tuple(literals)

    def actions(self, state, hand):
        facts = state.grounded.facts.positive
        held = dict(state.grounded.holdings).get(hand)
        for positive, name, args in self.literals:
            if ((name, *args) in facts) == positive:
                continue
            obj = args[0]
            if (
                name in {"inside", "nextto", "ontop", "under", "onfloor"}
                and positive
                and len(args) == 2
            ):
                if held != obj:
                    yield hand + "_grasp", obj
                yield hand + "_place_" + name, args[1]
                held = None
            elif name in {"toggledon", "on", "powered_on"}:
                if "switchon" in self.labels:
                    if (
                        (
                            "near",
                            "character",
                            obj,
                        )
                        not in facts
                        and ("nextto", "character", obj) not in facts
                        and "find" in self.labels
                    ):
                        yield "find", obj
                    yield "switchon" if positive else "switchoff", obj
                else:
                    yield "toggle_on" if positive else "toggle_off", obj
            elif name in {"stained", "dusty", "dirty"} and not positive:
                yield "clean", obj
            elif name in {"open", "closed"}:
                yield "open" if (name == "open") == positive else "close", obj
            elif name == "plugged_in":
                yield "plugin" if positive else "plugout", obj

    def __call__(self, policy, state):
        # Try finishing a pending action with goal entities first. Every proposed
        # prefix is evaluated with the same monitor as the actual decoder.
        sem = state.semantic
        if sem.ended:
            return
        if sem.pending and not sem.args:
            ids = policy.base_dfa.allowed_tokens(state.grammar)
            wanted = dict.fromkeys(
                self.labels.get(x) for _, _, args in self.literals for x in args
            )
            choices = list(
                dict.fromkeys(chain((x for x in wanted if x in ids), sorted(ids)))
            )
        else:
            choices = [None]
        for symbol in choices[:32]:
            child = state if symbol is None else policy.step(state, symbol)
            if child is None:
                continue
            finished = policy.adapter.finish(child.semantic)
            if finished is None or not policy.program.check_events(finished.events):
                continue
            prefix = () if symbol is None else (symbol,)
            if child.semantic.ended:
                yield prefix
                continue
            yield prefix + (self.eos,)
            for hand in ("right", "left"):
                tokens = tuple(chain.from_iterable(self.actions(finished.state, hand)))
                if tokens and all(token in self.labels for token in tokens):
                    yield prefix + tuple(self.labels[t] for t in tokens) + (self.eos,)
