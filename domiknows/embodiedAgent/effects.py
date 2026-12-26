"""Compile named action schemas and project their signed consequences.

A schema row is a conjunction of observed literals and a tuple of writes.
A leading ! negates a literal. The same implication may enable several rows.
"""
from functools import lru_cache

from domiknows.generation.dfa.predicate_monitor import PredicateBinding, _evaluate, compile_predicate_constraints


def conjunction(terms):
    from domiknows.graph.logicalConstrain import andL
    terms = tuple(terms)
    return terms[0] if len(terms) == 1 else andL(*terms)


def declare_effects(inputs, results, schemas):
    from domiknows.graph.logicalConstrain import ifL, notL, orL

    def literals(fields, names):
        def literal(name):
            atom = fields[name.lstrip("!")]("transition")
            return notL(atom) if name.startswith("!") else atom
        return conjunction(literal(name) for name in names)

    for name, rows in schemas.items():
        if len(rows) == 1:
            guard, writes = rows[0]
            ifL(literals(inputs, guard), literals(results, writes), name=name)
        else:
            ifL(orL(*(literals(inputs, guard) for guard, _ in rows)),
                conjunction(ifL(literals(inputs, guard), literals(results, writes))
                            for guard, writes in rows), name=name)


def compile_effects(graph, inputs, results):
    return compile_predicate_constraints(graph, [
        PredicateBinding(concept, prefix + name, "transition")
        for prefix, fields in (("input:", inputs), ("result:", results))
        for name, concept in fields.items()])


def project(program, values, bindings):
    """Interpret the compiled expression tree. No action or rule name dispatch."""
    additions, removals = set(), set()

    def assign(expression, truth=True):
        operator, *args = expression
        if operator == "ifL" and truth:
            if _evaluate(args[0], values):
                assign(args[1])
        elif operator == "andL" and truth:
            for child in args:
                assign(child)
        elif operator == "notL":
            assign(args[0], not truth)
        elif operator == "predicate" and args[0].startswith("result:"):
            (additions if truth else removals).update(bindings[args[0][7:]])
        else:
            raise ValueError(f"Unsupported effect consequence: {expression}")

    for rule in program.rules:
        if rule.expression[0] != "ifL":
            raise ValueError("Effect rules must be implications")
        assign(rule.expression)
    return additions, removals


@lru_cache(maxsize=32)
def schema_program(name, schema):
    from domiknows.graph import Concept, Graph
    rows = [row for _, group in schema for row in group]
    with Graph(name) as graph:
        event = Concept(name="effect_event")
        def fields(index, prefix):
            keys = sorted({term.lstrip("!") for row in rows for term in row[index]})
            return {k: event(name=prefix + k) for k in keys}
        inputs, results = fields(0, "observed__"), fields(1, "result__")
        declare_effects(inputs, results, dict(schema))
    return compile_effects(graph, inputs, results)


def effects(name, schema, observations, bindings):
    return project(schema_program(name, schema),
                   {"input:" + k: v for k, v in observations.items()}, bindings)
