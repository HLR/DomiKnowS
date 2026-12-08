"""Learn a capture precondition from the KAoS synthetic insurance mission export."""

import argparse
import json
from pathlib import Path

from ..grounded_facts import FactState
from ..rule_revision import (
    ActionSchema, GroundedAction, Outcome, PredicateSchema, RuleDomain, RuleRevisionEngine,
    TransitionEvidence,
)
from .revision_monitor import snapshot_document


DOMAIN = RuleDomain("kaos-insurance", (ActionSchema("inspect_roof", ("drone", "roof")),),
                    (PredicateSchema("camera_ready", ("drone",), writable=False),))
CAPTURE_OUTCOMES = {"inspection-completed": Outcome.APPLIED,
                    "capture-rejected": Outcome.PRECONDITION_REJECTED}


def transitions(runs):
    for run in runs:
        if run.get("simulated") is not True:
            raise ValueError("the example accepts synthetic mission observations")
        seen = set()
        for step, item in enumerate(run["events"]):
            event = item.get("result", {})
            outcome = CAPTURE_OUTCOMES.get(event.get("kind"))
            if item.get("kind") != "inspection" or outcome is None or event.get("reused"):
                continue
            evidence = event["evidence"]
            if (evidence["mission"] != run["mission"] or not evidence["aid"]
                    or evidence["aid"] in seen or type(evidence["cameraReady"]) is not bool):
                raise ValueError("invalid or duplicate capture evidence")
            seen.add(evidence["aid"])
            actor, roof = evidence["actor"], evidence["roof"]
            fact = frozenset({("camera_ready", actor)})
            before = FactState(positive=fact) if evidence["cameraReady"] else FactState(negative=fact)
            yield TransitionEvidence(run["mission"], step, GroundedAction("inspect_roof", (actor, roof)),
                                     before, FactState(), outcome, evidence["aid"])


def run_example(document, *, audit_log=None, snapshot_out=None):
    discovery = tuple(transitions(document["discovery"]))
    held_out = tuple(transitions(document["heldOut"]))
    engine = RuleRevisionEngine(DOMAIN, audit_log=audit_log)
    baseline = engine.active

    def correct(snapshot, row):
        expected = row.outcome is Outcome.APPLIED
        return snapshot.applicability(row.action, row.before) is expected

    for proposal in engine.propose(baseline, discovery):
        validation = engine.validate(baseline, proposal, held_out,
                                     lambda candidate: all(correct(candidate, row) for row in held_out))
        if validation.passed:
            break
    else:
        raise ValueError("no camera precondition passed held-out mission replay")
    if snapshot_out is not None:
        snapshot_out.write_text(json.dumps(snapshot_document(validation.candidate), indent=2) + "\n", encoding="utf-8")
    return {
        "endToEndMissionSuccess": {
            split: sum(len({report["roof"] for report in run["reports"]}) == 6 for run in document[split])
            for split in ("discovery", "heldOut")
        },
        "heldOutCorrect": {"baseline": sum(correct(baseline, row) for row in held_out),
                           "candidate": sum(correct(validation.candidate, row) for row in held_out),
                           "total": len(held_out)},
        "supportingMissions": len({episode for episode, _ in validation.supporting}),
        "conditions": [literal.predicate for literal in validation.edit.replacement.conditions],
        "activeVersion": engine.active.version,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--audit-log", type=Path)
    parser.add_argument("--snapshot-out", type=Path, help="Export the validated candidate for operator review")
    args = parser.parse_args()
    print(json.dumps(run_example(json.loads(args.evidence.read_text(encoding="utf-8")),
                                 audit_log=args.audit_log, snapshot_out=args.snapshot_out), indent=2))


if __name__ == "__main__":
    main()
