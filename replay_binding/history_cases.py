"""Independent finite oracles for the ten history examples. Only tests use the oracles."""
from collections import Counter
from itertools import product
import json
from pathlib import Path

from domiknows.embodiedAgent.history import (
    Witness, choose_hand, history_set, receipts, sequence_allowed, signed_closure,
)
from domiknows.embodiedAgent.obligations import ablate, holds
from domiknows.embodiedAgent.unity.commands import bind
from domiknows.generation.grounded_facts import GroundedState, Operation, combined

counts = Counter()


def check(number, actual, expected):
    assert actual == expected, (number, actual, expected)
    counts[number] += 1


bits = (False, True)
items = (None, "apple", "cup")
for left, right, obj in product(items, repeat=3):
    hand = {"left": left, "right": right}
    for grasp in bits:
        order = ("right", "left")
        if grasp:
            expected = "left" if right else "right"
        else:
            active = [key for key in order if hand[key]]
            expected = next((key for key in active if hand[key] == obj), (active or ["right"])[0])
        check(42, choose_hand(hand, obj, grasp), expected)
    for target, verb in product(("apple", "bowl"), ("pour", "putin")):
        if obj:
            bound = bind({0: ("pour", obj, target)}, 0, verb, ("bowl",), tuple(hand.items()))
            check(41, bound is not None, verb == "pour" and obj in hand.values() and target == "bowl")
            event = Witness.from_operation(Operation("pour", obj, target), (target,))
            for requested in items:
                check(40, event.matches(verb, (requested, "bowl")),
                      (verb, requested, "bowl") == ("pour", obj, target))

for before, after, release, placement in product(items, items, bits, bits):
    op = Operation("putin", "apple", "box", release=release, relation="inside" if placement else None)
    states = [GroundedState(holdings=(("right", value),)) for value in (before, after)]
    check(43, bool(receipts((), *states, op, ("box",))),
          release and placement and before == "apple" and after is None)

for predicate, other in (("open", "closed"), ("closed", "open"), ("dusty", None)):
    for name in ("box", "cup"):
        check(44, signed_closure({(predicate, name)}, set())[1], {(other, name)} if other else set())

for old, seen, reset in product(bits, repeat=3):
    check(45, bool(history_set({1} if old else set(), {1} if seen else set(), reset=reset)),
          seen or (old and not reset))

for expected, cycle, index, skill in product((None, (), ("a", "b")), ((), ("a", "b")), range(6), (None, "a", "b")):
    valid = True
    if expected is not None:
        valid = index == len(expected) if skill is None else expected[index:index+1] == (skill,)
    if cycle:
        valid &= index % 2 == 0 if skill is None else ("a", "b")[index % 2] == skill
    check(46, sequence_allowed(expected, cycle, index, skill), valid)

for args in product(bits, repeat=5):
    check(47, holds("empty_plan", **dict(zip(("proven", "sequence_done", "history_met", "length_met", "pending"), args))),
          args == (True, True, True, True, False))

for size in range(5):
    for values in product((True, False, None), repeat=size):
        expected = False if False in values else True if values and all(values) else None
        check(48, combined("goal_completion", values).satisfied, expected)

for toggle in (False, True, False):
    with ablate(*(("witness", "consistent", "distinct", "preferred") if toggle else ())):
        for x, y in product(bits, repeat=2):
            check(49, holds("witness", holds=x, earlier=y), not toggle and x and not y)
            check(49, holds("preferred", eligible=x, dominated=y), not toggle and x and not y)
            check(49, holds("consistent", positive=x, negative=y), toggle or not (x and y))
            check(49, holds("distinct", transfer=x, same=y), toggle or not (x and y))

print(sum(counts.values()), counts)
Path(__file__).with_suffix(".json").write_text(json.dumps(counts, indent=2))
