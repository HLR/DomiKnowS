"""Finite grounded plan repairs. Only the original product DFA can certify a plan."""
from itertools import islice
from collections import deque


def prerequisites(operations, facts, entities):
    """Open enclosing fixtures before extraction and prepare tools before use."""
    opened = {f[1] for f in facts if len(f) == 2 and f[0] == "open"}
    closed = {f[1] for f in facts if len(f) == 2 and f[0] == "closed"}
    parents = {f[1]: f[2] for f in sorted(facts) if len(f) == 3 and f[0] == "inside"}
    prepared = set()
    for action, obj in operations:
        ancestors = []
        current = obj
        while current in parents and current not in ancestors:
            ancestors.append(current)
            current = parents[current]
        for child in reversed(ancestors):
            receiver = parents[child]
            if receiver in closed and receiver not in opened:
                yield "open", receiver
                opened.add(receiver)
        if action.endswith("place_inside") and obj in closed and obj not in opened:
            yield "open", obj
            opened.add(obj)
        if action in ("clean", "slice") and action not in prepared:
            names = ("rag_", "sponge_", "towel_") if action == "clean" else ("knife_", "carving_knife_")
            tool = next((x for x in entities if x.startswith(names)), None)
            if tool:
                yield "left_grasp", tool
                prepared.add(action)
        if action == "open":
            if obj in opened:
                continue
            opened.add(obj)
        if action == "close":
            opened.discard(obj)
        yield action, obj


def split_operations(tokens, actions, entities):
    """Preserve zero and multiple arguments as emitted by the domain."""
    ops = []
    for token in tokens:
        if token in actions:
            ops.append([token])
        elif ops and token in entities:
            ops[-1].append(token)
        else:
            return ()
    return tuple(map(tuple, ops))


def repairs(op, grounded, entities):
    """Suggest missing steps from the current successor, never grant facts."""
    if len(op) != 2:
        return
    action, obj = op
    facts = grounded.facts.positive
    held = dict(grounded.holdings)
    if ("frozen", obj) in facts and action != "unfreeze":
        yield (("unfreeze", obj),)
    if action.endswith("_grasp"):
        hand = action.split("_")[0]
        if held.get(hand) and held[hand] != obj:
            yield ((hand + "_release", held[hand]),)
    if action == "clean":
        for tool in entities:
            if tool.startswith(("sponge_", "rag_", "towel_")) and ("soaked", tool) not in facts:
                grasp = () if tool in held.values() else (("left_grasp", tool),)
                yield grasp + (("soak", tool),)
                for tap in entities:
                    if tap.startswith(("sink_", "faucet_")):
                        yield grasp + (("toggle_on", tap), ("soak", tool), ("toggle_off", tap))
                break
    prepared = tuple(prerequisites((op,), facts, entities))
    if prepared and prepared[:-1]:
        yield prepared[:-1]
    if action != "find":
        yield (("find", obj),)


def outstanding(literals, grounded):
    """Rank final-state proposals only. The product DFA decides satisfaction."""
    facts = grounded.facts.positive
    return tuple(dict.fromkeys((positive, name, tuple(args))
        for positive, name, args in literals if ((name, *args) in facts) != positive))


def residual_options(planner, semantic):
    """Prefer a consistent binding with fewer unfulfilled conditions."""
    from .quantified import consistent_placements
    groups = {}
    for group in islice(planner.alternatives, 64):
        bound = tuple(consistent_placements(group))
        missing = outstanding(bound, semantic.grounded)
        if missing:
            groups.setdefault(missing, len(missing))
    for missing in sorted(groups, key=groups.get)[:4]:
        # Transform objects before placing them, close containers last.
        def priority(literal):
            pos, name, _ = literal
            if name in ("open", "closed"):
                return 0 if pos == (name == "open") else 4
            if name in ("frozen", "soaked", "sliced", "dusty", "stained", "dirty"):
                return 1
            return 3 if name in ("inside", "ontop", "nextto", "next_to", "under") else 2
        yield tuple(sorted(missing, key=priority))


def dead_prefix(policy, state):
    """Some compiled grammars transition to an explicit rejecting sink."""
    grammar = getattr(policy, "base_dfa", None)
    return state is None or getattr(state, "grammar", None) in getattr(grammar, "dead_states", ())


def paired_hands(ops, grammar, start, labels):
    """Bind grasp and placement together, keeping the proposed object and receiver.

    Try both hands for each pair. A consistent alternate hand can be necessary
    even when the original grasp alone is legal. Leave unrelated actions intact.
    """
    dead = getattr(grammar, "dead_states", ())
    def advance(cur, op):
        for token in op:
            if token not in labels:
                return None
            cur = grammar.step(cur, labels[token])
            if cur is None or cur in dead:
                return None
        return cur

    result = []
    cur = start
    for i, op in enumerate(ops):
        if op[0] in ("left_grasp", "right_grasp"):
            side = op[0].split("_")[0]
            j = i + 1
            while j < len(ops) and ops[j][0] in ("open", "find", "walk"):
                j += 1
            if j < len(ops) and ops[j][0].startswith(side + "_place_"):
                for hand in (side, "left" if side == "right" else "right"):
                    grasp = (hand + "_grasp", *op[1:])
                    place = (hand + ops[j][0][len(side):], *ops[j][1:])
                    probe = cur
                    for part in (grasp, *ops[i+1:j], place):
                        probe = advance(probe, part)
                        if probe is None:
                            break
                    if probe is not None:
                        op = grasp
                        ops = (*ops[:j], place, *ops[j+1:])
                        break
                else:
                    return ()
        # A previous grasp may have rebound this placement.
        if "_place_" in op[0]:
            op = ops[i]
        cur = advance(cur, op)
        if cur is None:
            return ()
        result.append(op)
    return tuple(result)


def grounded_search(guide, state, budget, emittable, limit):
    """Search continuations by completed operation, reusing verified prefixes."""
    planner = guide.planner
    facts = state.semantic.grounded.facts.positive
    labels = planner.labels
    seen = set()
    frontier, fixes, goals, paired = deque(), deque(), deque(), deque()
    for path in islice(guide.propose(state), 256):
        body = path[:-1]
        ops = split_operations(map(guide.name, body), guide.policy.adapter.world.actions, planner.entities)
        if not ops:
            continue
        prepared = tuple(prerequisites(ops, facts, planner.entities)) if all(len(x) == 2 for x in ops) else ops
        for seq in (prepared, ops):
            if seq and seq not in seen:
                seen.add(seq)
                frontier.append((state, (), seq))
                if not guide.policy.adapter.trace_goal:
                    bound = paired_hands(seq, guide.policy.base_dfa, state.grammar, labels)
                    if bound and bound != seq and bound not in seen:
                        seen.add(bound)
                        paired.append((state, (), bound))
    # Keep several alternative assignments alive, without paying for each
    # vocabulary entry at each depth. Favor advancing a viable complete chain.
    seen.clear()
    # Interleave independent assignments, prerequisite repairs and residual
    # goals. Continue a branch within its own lane, without starving the others.
    residual = deque()
    def enqueue_residual(current, prefix, semantic, previous=None):
        if guide.policy.adapter.trace_goal or not getattr(planner, "alternatives", ()):
            return
        from copy import copy
        from types import SimpleNamespace
        options = list(residual_options(planner, semantic))
        if not options:
            return
        guide.remaining_literals = options[0]
        if previous is not None and len(options[0]) >= previous:
            return
        local = copy(planner)
        for group in options:
            local.alternatives = (group,)
            for path in islice(local.proposals(guide.policy, SimpleNamespace(semantic=semantic)), 2):
                ops = split_operations(map(guide.name, path[:-1]), guide.policy.adapter.world.actions,
                                       planner.entities)
                if not ops or any(len(op) != 2 for op in ops):
                    continue
                seq = tuple(prerequisites(ops, semantic.grounded.facts.positive, planner.entities))
                if seq and len(prefix) + 2 * len(seq) < budget:
                    residual.append((current, prefix, seq))
    enqueue_residual(state, (), state.semantic)
    cycle = (paired, frontier, fixes, goals, frontier, residual)
    turn = 0
    expanded = set()
    while any(cycle) and limit > 0:
        lane = cycle[turn % len(cycle)]
        turn += 1
        if not lane:
            continue
        current, prefix, ops = lane.popleft()
        if not ops:
            continue
        op, rest = ops[0], ops[1:]
        if not all(token in labels for token in op):
            continue
        pair = tuple(labels[token] for token in op)
        if emittable is not None and not set((*pair, guide.eos)) <= emittable:
            continue
        trial = prefix + pair
        if len(trial) >= budget or (trial, rest) in seen:
            continue
        seen.add((trial, rest))
        limit -= 1
        child = current
        for token in pair:
            child = guide.policy.step(child, token)
            if dead_prefix(guide.policy, child):
                child = None
                break
        if child is None or op[0] in ("slice", "clean", "cook"):
            for extra in repairs(op, current.semantic.grounded, planner.entities):
                if len(fixes) >= 96:
                    break
                if all(x[0] in guide.policy.adapter.world.actions for x in extra):
                    # Suppress cycles of conflicting prerequisites.
                    suffix = tuple(labels.get(t) for x in extra for t in x)
                    if suffix and prefix[-len(suffix):] != suffix and op not in extra:
                        fixes.append((current, prefix, extra + ops))
        if child is None:
            continue
        end = guide.policy.step(child, guide.eos)
        if end is not None and guide.policy.is_accepting(end) and guide.verify(state, trial + (guide.eos,)):
            return trial + (guide.eos,)
        if not guide.policy.adapter.trace_goal and (not rest or lane is residual) and len(residual) < 24:
            # A completed argument list can still have a pending world effect.
            finished = guide.policy.adapter.finish(child.semantic)
            if finished is not None and guide.policy.program.check_events(finished.events):
                previous = None
                if rest:
                    old = next(residual_options(planner, current.semantic), ())
                    previous = len(old)
                enqueue_residual(child, trial, finished.state, previous)
        if rest:
            lane.appendleft((child, trial, rest))
            if len(rest) > 1 and len(frontier) < 128:
                frontier.append((current, prefix, rest))
        elif child not in expanded and len(expanded) < 20 and len(goals) < 48:
            # A legal chain can still fail EOS. Recompute the unsatisfied
            # literals from the successor and certify every added operation.
            expanded.add(child)
            for path in islice(guide.propose(child), 9):
                tail = split_operations(map(guide.name, path[:-1]), guide.policy.adapter.world.actions,
                                        planner.entities)
                if tail and len(trial) + len(path) <= budget and tail != ops:
                    goals.append((child, trial, tail))
    return None
