"""Scorer-only partial credit from source simulator execution evidence."""

LIFT_WEIGHT = 0.25
VLA_PROGRESS_REWARD = "verified_lift_reward"


def verified_lift_reward(row):
    """Credit a physically observed lift of the task's independently specified object."""
    if row.get("generation_error"):
        return 0.0
    if row["success"]:
        return 1.0
    native = row.get("native") or {}
    trace = native.get("trace") or {}
    target = trace.get("requested")
    operations = trace.get("operations", ())
    if not isinstance(target, str) or not target or not operations or operations[-1].get("subject") != target:
        return 0.0
    # A correct pointer, reported contact, or a destination argument alone is
    # insufficient. Trace.held_lift requires actual contact during a height gain.
    return LIFT_WEIGHT if any(op.get("subject") == target and op.get("held_lift") is True
                              for op in operations) else 0.0
