"""Select the longest executable guard prefix without rewriting any earlier action."""
import re
from .extensions import EXTENSIONS


def select(script, operations, available=()):
    if not operations:
        raise ValueError("No requested preflights")
    for op in operations:
        i = op["index"]
        if type(i) is not int or not 0 <= i < len(script) or script[i] != op["command"]:
            raise ValueError("Plan and measurement index disagree")
    limit = max(op["index"] for op in operations) + 1
    for i, line in enumerate(script[:limit]):
        match = re.match(r"^\[([A-Za-z_]+)\]", line)
        if not match:
            raise ValueError("Invalid script command")
        verb = match[1].upper()
        if verb in EXTENSIONS and verb not in available:
            return script[:i], dict(operation=i, verb=verb, line=line)
    return script[:limit], None
