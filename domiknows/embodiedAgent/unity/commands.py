"""Sidecar for explicit VH scripts supplied to replay, never inferred from goals."""
import re
from typing import NamedTuple


class BoundTransfer(NamedTuple):
    destination: str
    source: str


TRANSFER = {"putback", "putin", "pour"}


def sources(lines):
    result = {}
    for i, line in enumerate(lines):
        action = re.match(r"\[(\w+)\]", line.strip())
        if not action:
            raise ValueError("Invalid command")
        name = action[1].lower()
        if name in TRANSFER:
            items = re.findall(r"<(\w+)>\s*\((?:\d+\.)?(\d+)\)", line)
            if len(items) != 2 or line.count("<") != 2:
                raise ValueError("Expected source and destination")
            result[i] = (name, *(n.lower()+"_"+k for n,k in items))
    return result


def bind(bindings, index, name, args, holdings):
    if not bindings:
        return args
    if index not in bindings:
        return None if name in TRANSFER else args
    verb, source, destination = bindings[index]
    if (verb != name or tuple(args) != (destination,) or source == destination
            or source not in dict(holdings).values()):
        return None
    # Keep the existing receiver in slot zero for compact transition semantics.
    return BoundTransfer(destination, source)

