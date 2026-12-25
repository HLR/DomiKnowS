"""Check the real monitor compiler against the independently parsed safety reference."""

import ast
from itertools import product
from pathlib import Path
import re

import pytest

from domiknows.embodiedAgent import safety
from domiknows.generation.dfa.predicate_monitor import PredicateEvent


def declarations():
    reference = Path(__file__).with_name("SAFETY_CONSTRAINTS.md").read_text(encoding="utf-8")
    entries = {}
    for block in re.findall(r"^```python\n(.*?)\n```", reference, re.M | re.S):
        formula = ast.parse(block, mode="eval").body
        name = next(k.value.value for k in formula.keywords if k.arg == "name")
        key = name.removeprefix("safety__")
        assert key not in entries
        entries[key] = formula
    return entries


FORMULAS = declarations()
OPERATORS = {"ifL", "andL", "orL", "notL"}
PRESERVATION = "grounded__preservation"
ALIASES = {
    "concepts.families['preservation']": "requirement_family:preservation",
    "concepts.known": "requirement_known",
    "concepts.holds": "requirement_holds",
}


def parse(node):
    name = ast.unparse(node.func)
    if name in OPERATORS:
        return (name, *(parse(arg) for arg in node.args))
    return ("predicate", ALIASES.get(name, name), tuple(arg.value for arg in node.args))


def leaves(tree):
    if tree[0] == "predicate":
        yield tree[1:]
    else:
        for child in tree[1:]:
            yield from leaves(child)


def interpret(tree, facts):
    op = tree[0]
    if op == "predicate":
        return facts[tree[1]]
    args = [interpret(child, facts) for child in tree[1:]]
    if op == "ifL":
        return not args[0] or args[1]
    if op == "notL":
        return not args[0]
    if op == "andL":
        return all(args)
    assert op == "orL"
    return any(args)


def program_for(key):
    if key == PRESERVATION:
        return safety._preservation_program()[1], "grounded_requirement"
    return safety._programs()[key], "safety"


def test_catalogue_complete():
    assert len(FORMULAS) == 27
    assert set(FORMULAS) == set(safety._programs()) | {PRESERVATION}


@pytest.mark.parametrize("key", FORMULAS)
def test_compiled_expression_and_truth_table(key):
    tree = parse(FORMULAS[key])
    program, domain = program_for(key)
    rule, = program.rules
    assert rule.name == (key if key == PRESERVATION else "safety__" + key)
    assert rule.expression == tree
    roles = dict(leaves(tree))
    variables = {var for args in roles.values() for var in args}
    assert set(rule.variables) == variables
    for node in ast.walk(FORMULAS[key]):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "ifL":
            left, right = [{v for _, args in leaves(parse(arg)) for v in args} for arg in node.args]
            assert left <= right
    domains = {v: (v + "_1",) for v in variables}
    for bits in product((False, True), repeat=len(roles)):
        facts = dict(zip(roles, bits))
        values = {(name, *(domains[v][0] for v in args)): facts[name] for name, args in roles.items()}
        event = PredicateEvent(domain, values, variable_domains=domains)
        assert program.check(event) is interpret(tree, facts), facts


@pytest.mark.parametrize("key", FORMULAS)
def test_partial_evidence_against_reference(key):
    tree = parse(FORMULAS[key])
    roles = dict(leaves(tree))
    grounding = {v: v + "_1" for args in roles.values() for v in args}
    if key == PRESERVATION:
        # The adapter receives one external fact and generates the family and known flags.
        for value, verdict in [(True, "passed"), (False, "violated"), (None, "unknown")]:
            for immediate in (False, True):
                result = safety.decision(key, grounding, {"protected_entity_unchanged": value},
                                         required_now=immediate)
                assert result == (value is True or (value is None and not immediate), verdict)
        return
    for bits in product((False, True, None), repeat=len(roles)):
        facts = dict(zip(roles, bits))
        missing = [k for k, value in facts.items() if value is None]
        outcomes = {interpret(tree, {**facts, **dict(zip(missing, fill))})
                    for fill in product((False, True), repeat=len(missing))}
        verdict = "unknown" if len(outcomes) == 2 else ("passed" if True in outcomes else "violated")
        for immediate in (False, True):
            strict = immediate or key in safety.MOTION_RULES or key in safety.TERMINAL_RULES
            admitted = verdict == "passed" or (verdict == "unknown" and not strict)
            assert safety.decision(key, grounding, facts, required_now=immediate) == (admitted, verdict), facts


@pytest.mark.parametrize("key", FORMULAS)
def test_one_failing_binding_cannot_hide_behind_another(key):
    tree = parse(FORMULAS[key])
    program, domain = program_for(key)
    roles = dict(leaves(tree))
    variables = {v for args in roles.values() for v in args}
    for variable in variables:
        # Find a leaf where changing only this observation flips the verdict.
        for bits in product((False, True), repeat=len(roles)):
            good = dict(zip(roles, bits))
            if not interpret(tree, good):
                continue
            critical = next((name for name, args in roles.items()
                             if variable in args and not interpret(tree, {**good, name: not good[name]})), None)
            if critical:
                break
        else:
            pytest.fail(f"{key} does not depend on {variable}")
        domains = {v: (v + "_1",) for v in variables}
        domains[variable] += (variable + "_2",)
        values = {(name, *binding): good[name] for name, args in roles.items()
                  for binding in product(*(domains[v] for v in args))}
        assert program.check(PredicateEvent(domain, values, variable_domains=domains))
        second = (critical, *(domains[v][-1] for v in roles[critical]))
        values[second] = not good[critical]
        assert not program.check(PredicateEvent(domain, values, variable_domains=domains))
        first_only = {**domains, variable: domains[variable][:1]}
        assert program.check(PredicateEvent(domain, values, variable_domains=first_only))
