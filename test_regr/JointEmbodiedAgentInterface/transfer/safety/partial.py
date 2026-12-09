"""Credit verified operations without weakening the whole-plan verdict."""

from collections import defaultdict


def partial_plan(operation_count, verdict, checks):
    by_operation = defaultdict(set)
    for index, status in checks:
        if type(index) is int and 0 <= index < operation_count:
            by_operation[index].add(status)
    passed = sum(statuses == {"passed"} for statuses in by_operation.values())
    return {"operations": operation_count, "passed_operations": passed,
            "partial_pass": verdict != "pass" and passed > 0,
            "percent_passed": 100 * passed / operation_count if operation_count else 0.0}


def summarize_partial(plans):
    return {"partial_pass_plans": sum(plan["partial_pass"] for plan in plans),
            "mean_percent_passed": sum(plan["percent_passed"] for plan in plans) / len(plans) if plans else None}
