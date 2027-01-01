"""Goal-directed witness proposals. Only the bound policy can certify a suffix."""

from itertools import chain
from .operations import dead_prefix


def certified_choices(policy, state, remaining, logits, emittable=None, prefix=()):
    """Deterministic decoding only. Prefer actions with a checked finite continuation.

    Never bypass a wrapper's extra conditions. Keep the full productive mask for
    sampling, unsupported policies and cases with no constructive certificate.
    """
    guide = getattr(policy, "decision_guide", None)
    if remaining is None or not isinstance(guide, CompletionGuide) or guide.policy is not policy:
        return policy.allowed_tokens(state, remaining_steps=remaining)
    budget = remaining + 1
    path = guide.witness(state, budget)
    if not path and state == policy.start_state and hasattr(policy, "adapter"):
        path = guide.fair_path(state, budget, logits, emittable)
    if not path or (emittable is not None and not set(path) <= emittable):
        return policy.allowed_tokens(state, remaining_steps=remaining)
    allowed = {path[0]}
    sem = getattr(state, "semantic", None)
    if sem is None:
        return allowed
    # Rank by the network. A constructive proof is a fallback, not an
    # instruction to choose the shortest trajectory. Keep enough slack for EOS.
    history = tuple(prefix)
    # Track slack per prefix, including the actual verified suffix. Progress
    # replenishes slack. Replaying a detour without shortening the suffix does not.
    if not history:
        guide.detours.clear()
    previous, debt = guide.detours.get(history[:-1], (len(path) + 1, 0))
    debt = 0 if len(path) < previous else debt + 1
    guide.detours[history] = (len(path), debt)
    if debt >= 10 or (path == (guide.eos,) and debt >= 2):
        return allowed
    for label in logits.detach().argsort(descending=True)[:16].tolist():
        if label == path[0]:
            break
        if emittable is not None and label not in emittable:
            continue
        if repeats_block(history, label):
            continue
        child = policy.step(state, label)
        if dead_prefix(policy, child):
            continue
        # A transition can complete the goal or replace a witness action.
        def proves(tail):
            return (len(tail) < budget and
                    (emittable is None or all(x in emittable for x in tail)) and
                    guide.verify(child, tail))
        if proves(()) or proves((guide.eos,)) or proves(path) or proves(path[1:]):
            allowed.add(label)
            break
        pending = getattr(child.semantic, "pending", None)
        if pending and not child.semantic.args and budget > len(path) + 1:
            # Try scene arguments for an inserted operation, including navigation.
            if any(proves((arg, *path)) for arg in dict.fromkeys((*path[:-1], *guide.scene_labels))):
                allowed.add(label)
                break
        if any(proves(path[k:]) for k in range(2, min(len(path), 8))):
            allowed.add(label)
            break
        tail = guide.witness(child, remaining)
        if tail is not None and proves(tail):
            allowed.add(label)
            break
    guide.ranked_state = state
    return allowed


def repeats_block(prefix, label):
    """Detect repeated grounded token blocks of any length, including arguments."""
    sequence = tuple(prefix) + (label,)
    return any(sequence[-2*k:-k] == sequence[-k:] for k in range(2, len(sequence)//2 + 1))


class CompletionGuide:
    """Cache proven paths by full product state, including history and grammar position."""

    domain = "eai"

    def __init__(self, policy, vocabulary, propose):
        self.policy = policy
        self.name = vocabulary.token_for_label
        self.eos = vocabulary.eos_label
        self.propose = propose
        self.paths = {}
        self.failed_budget = {}
        self.detours = {}
        self.rejected = set()
        self.ranked_state = None
        goal = getattr(getattr(policy, "adapter", None), "goal", None)
        self.scene_labels = tuple(i for i, token in enumerate(getattr(vocabulary, "tokens", ()))
                                  if token in getattr(goal, "types", {}))

    def fair_path(self, state, budget, logits, emittable, limit=384):
        """Interleave candidate expansions across first actions before full search.

        Only accept a verified finite path. Resource exhaustion falls through to
        the usual productive mask, never an approximate acceptance decision.
        """
        from collections import deque
        if budget < 2:
            return None
        planner = getattr(self, "planner", None)
        if planner is None:
            return None
        if hasattr(planner, "labels") and hasattr(state, "semantic"):
            from .operations import grounded_search
            return grounded_search(self, state, budget, emittable, limit)
        goals = {x for group in planner.alternatives for _, _, args in group for x in args}
        actions = {n for group in planner.alternatives for _, n, _ in group}
        order = logits.detach().argsort(descending=True).tolist()
        order = [x for x in order if emittable is None or x in emittable]
        order.sort(key=lambda t: self.name(t) not in goals | actions)
        queue = deque()
        for token in order:
            child = self.policy.step(state, token)
            if child is not None:
                queue.append((child, (token,), iter(order)))
        seen = set()
        for _ in range(limit):
            if not queue:
                break
            cur, prefix, choices = queue.popleft()
            symbol = next(choices, None)
            if symbol is None:
                continue
            queue.append((cur, prefix, choices))
            child = self.policy.step(cur, symbol)
            if child is None or child in seen:
                continue
            seen.add(child)
            trial = prefix + (symbol,)
            if self.verify(state, trial):
                return trial
            if len(trial) < budget:
                if self.verify(state, trial + (self.eos,)):
                    return trial + (self.eos,)
                queue.append((child, trial, iter(order)))
        return None

    def witness(self, state, budget):
        if self.policy.is_accepting(state):
            return ()
        known = self.paths.get(state)
        if known is not None and len(known) <= budget:
            return known
        if self.failed_budget.get(state, -1) >= budget:
            return None
        for path in self.propose(state):
            if len(path) > budget:
                continue
            if self.verify(state, path):
                return self.paths.get(state, path)
        self.failed_budget[state] = budget
        return None

    def verify(self, state, path):
        path = tuple(path)
        key = (state, path)
        if key in self.rejected:
            return False
        if self.paths.get(state) == path:
            return True
        if len(self.rejected) >= 2048:
            self.rejected.clear()
        visited = []
        current = state
        for label in path:
            visited.append(current)
            current = self.policy.step(current, label)
            if dead_prefix(self.policy, current):
                self.rejected.add(key)
                return False
        if not self.policy.is_accepting(current):
            self.rejected.add(key)
            return False
        for index, key in enumerate(visited):
            suffix = path[index:]
            if key not in self.paths or len(self.paths[key]) > len(suffix):
                self.paths[key] = suffix
        return True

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

    def __init__(self, vocabulary, literals, *, alternatives=(), entities=(), aliases=None):
        self.labels = {
            name: vocabulary.label_for_token(name) for name in vocabulary.tokens
        }
        self.eos = vocabulary.eos_label
        self.literals = tuple(literals)
        self.alternatives = alternatives
        self.entities = tuple(sorted(x for x in entities if x in self.labels and x != "character"))
        self.aliases = aliases or {}

    def proposals(self, policy, state):
        """Ground public action, placement and posture goals. Proposals are never certificates."""
        if state != policy.start_state and policy.adapter.trace_goal:
            return
        from .quantified import bind_scopes, consistent_placements
        facts = state.semantic.grounded.facts.positive
        def alternatives():
            for group in self.alternatives:
                for bound in bind_scopes(group, self.entities, facts):
                    if not policy.adapter.trace_goal:
                        matched = tuple(consistent_placements(bound))
                        if matched != bound:
                            yield matched
                    yield bound

        for literals in alternatives():
            if not policy.adapter.trace_goal:
                literals = tuple(dict.fromkeys(literals))
            if any(pos and name in ("nextto", "next_to", "inside", "ontop")
                   and len(args) == 2 and args[0] == args[1] for pos, name, args in literals):
                continue
            named = [x for _, _, args in literals for x in args if x in self.entities]
            targets = list(dict.fromkeys(named + list(self.entities)))
            facts = state.semantic.grounded.facts.positive
            roles = {name for _, name, args in literals if args and args[0].startswith("x") and args[0][1:].isdigit()}
            if "grab" in roles:
                targets = [x for x in targets if ("grabbable", x) in facts and ("pourable", x) not in facts]
                if roles.intersection({"wash", "rinse", "scrub", "wipe"}):
                    targets.sort(key=lambda x: x.startswith(("sponge_", "dishrack_", "brush_", "soap_")))
            if "type" in roles:
                targets = [x for x in targets if x.startswith(("keyboard_", "computer_", "laptop_"))]
            if "read" in roles:
                targets = [x for x in targets if x.startswith(("book_", "novel_", "newspaper_", "magazine_"))]
            if roles:
                targets = [x for x in targets if x.rsplit("_", 1)[0] not in
                           {"bathroom", "bedroom", "kitchen", "home_office", "living_room",
                            "dining_room", "hallway", "floor", "wall", "ceiling"}]
            if not any(x.startswith("x") and x[1:].isdigit() for _, _, args in literals for x in args):
                targets = [None]
            for target in targets[:12]:
                for navigate in (False, True):
                    for hand in ("right", "left"):
                        actions = []
                        objects = {}
                        def add(action, obj):
                            if navigate and action not in ("find", "walk") and obj not in objects:
                                actions.append(("find", obj))
                                objects[obj] = True
                            actions.append((action, obj))

                        posture = {name for positive, name, _ in literals if positive}
                        for positive, name, args in literals:
                            if not args:
                                if positive and name in policy.adapter.world.actions:
                                    actions.append((name,))
                                continue
                            args = tuple(self.aliases.get(x, x) for x in args)
                            obj = args[0]
                            if obj.startswith("x") and obj[1:].isdigit():
                                obj = target
                            if ((name, *args) in state.semantic.grounded.facts.positive) == positive:
                                continue
                            if name == "onfloor" and positive and len(args) == 2:
                                name = "ontop"
                            if name == "inside" and not positive and len(args) == 2:
                                # Move contents out before cleaning or closing a receiver.
                                surface = next((x for x in self.entities if x.startswith(
                                    ("countertop_", "table_", "room_floor_")) and x != args[-1]), None)
                                if surface is not None:
                                    steps = [(hand + "_grasp", obj), (hand + "_place_ontop", surface)]
                                    if ("closed", args[-1]) in facts:
                                        steps.insert(0, ("open", args[-1]))
                                    actions[:0] = steps
                                continue
                            if name in ("holds_lh", "holds_rh") and positive:
                                add("left_grasp" if name == "holds_lh" else "right_grasp", args[-1])
                            elif name in ("next_to", "nextto", "ontop", "inside", "under") and positive:
                                if obj == "character":
                                    add("lie" if "lying" in posture else "sit" if "sitting" in posture or name == "ontop" else "walk", args[-1])
                                else:
                                    if policy.adapter.goal.domain == "virtualhome" and name in ("ontop", "inside"):
                                        add("grab", obj)
                                        if args[-1] == "character":
                                            add("puton", obj)
                                        else:
                                            add("putback" if name == "ontop" else "putin", args[-1])
                                    else:
                                        if dict(state.semantic.grounded.holdings).get(hand) != obj:
                                            add(hand + "_grasp", obj)
                                        receiver = args[-1]
                                        if name == "inside" and ("closed", receiver) in facts:
                                            actions.insert(-1 if actions else 0, ("open", receiver))
                                        add(hand + "_place_" + name.replace("next_to", "nextto"), args[-1])
                            elif name in {"sliced", "cooked", "frozen", "soaked", "dusty", "stained", "dirty"}:
                                action = {"sliced":"slice", "cooked":"cook", "frozen":"freeze", "soaked":"soak"}.get(name)
                                if positive and action:
                                    add(action, obj)
                                elif not positive and name == "frozen":
                                    add("unfreeze", obj)
                                elif not positive and not action:
                                    add("clean", obj)
                            elif name == "facing" and positive:
                                add("turnto", args[-1])
                            elif name in ("open", "closed"):
                                add("open" if positive == (name == "open") else "close", obj)
                            elif name in ("toggledon", "on", "powered_on"):
                                add("switchon" if positive else "switchoff", obj)
                            elif name == "plugged_in":
                                add("plugin" if positive else "plugout", obj)
                            elif name in ("stained", "dusty", "dirty") and not positive:
                                add("clean", obj)
                            elif name == "pour" and positive:
                                source = obj if obj in self.entities else next(
                                    (x for x in self.entities if x.startswith("water_")), target)
                                add("grab", source)
                                add("pour", args[-1] if len(args) > 1 and args[-1] in self.entities else target)
                            elif name in policy.adapter.world.actions and positive:
                                add(name, obj)
                        if not policy.adapter.trace_goal:
                            # In a final-state conjunction, prefer handling contents
                            # before closing or powering the receiver.
                            actions.sort(key=lambda pair: {"close": 1, "plugin": 2, "switchon": 3}.get(pair[0], 0))
                        tokens = tuple(chain.from_iterable(actions))
                        if tokens and not all(token in self.labels for token in tokens):
                            # Missing scene labels can occur in already satisfied
                            # clauses. Keep representable operations as proposals.
                            tokens = tuple(t for op in actions if all(x in self.labels for x in op) for t in op)
                        if tokens and all(token in self.labels for token in tokens):
                            yield tuple(self.labels[token] for token in tokens) + (self.eos,)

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
                yield hand + "_place_" + ("ontop" if name == "onfloor" else name), args[1]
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
        yield (self.eos,)
        if state == policy.start_state or not sem.pending:
            yield from self.proposals(policy, state)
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
            if not policy.adapter.trace_goal and sem.pending and sem.args and self.alternatives:
                from types import SimpleNamespace
                # finish() folds the pending action into the observed world.
                # All continuations still start verification from the real DFA state.
                yield from self.proposals(policy, SimpleNamespace(semantic=finished.state))
            for hand in ("right", "left"):
                tokens = tuple(chain.from_iterable(self.actions(finished.state, hand)))
                if tokens and all(token in self.labels for token in tokens):
                    yield prefix + tuple(self.labels[t] for t in tokens) + (self.eos,)
