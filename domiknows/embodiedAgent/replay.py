"""Keep reference verdicts independent of execution and recovery."""
from .planning import SafetyDFA, validate


def compare(policy, labels):
    labels = tuple(labels)
    original = policy.base_dfa if isinstance(policy, SafetyDFA) else policy
    baseline = validate(original, labels)
    return {"benchmark": baseline, "selected": baseline if original is policy else validate(policy, labels)}
