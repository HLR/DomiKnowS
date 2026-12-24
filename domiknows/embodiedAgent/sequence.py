"""Generation rules shared by raw action tokens and progress-state grammars."""
from domiknows.generation import mark_for_dfa
from domiknows.graph.logicalConstrain import andL, atLeastAL, atMostAL, ifL, notL, orL


def one_of(values):
    values = tuple(values)
    if not values:
        raise ValueError("A token or state group must be nonempty")
    return values[0] if len(values) == 1 else orL(*values)


def occurrence(predicate, count, name, *, minimum=False):
    """Bound a token, its complement, or a disjunction of token predicates."""
    operator = atLeastAL if minimum else atMostAL
    return mark_for_dfa(operator(predicate, int(count), name=name))


def plan_frame(ctx, eos, budget, *, closure_name, budget_name):
    """Close the suffix after EOS and limit non-padding positions."""
    closure = ifL(
        ctx.is_before_rel("before"),
        ifL(ctx.token_value(eos, "first", path=("before", ctx.first_token)),
            ctx.token_value(eos, "next", path=("before", ctx.second_token))),
        name=closure_name,
    )
    return (mark_for_dfa(closure),
            occurrence(notL(ctx.token_value(eos, "position")), budget, budget_name))


def initial(ctx, allowed):
    """Allowed predicates are bound through the sequence-start relation."""
    return ifL(ctx.sequence_start("start"), one_of(allowed))


def successors(ctx, edge, transitions, *, name=None):
    """For each matching source require an allowed immediate successor."""
    rules = [ifL(source, target) for source, target in transitions]
    if not rules:
        raise ValueError("No transitions supplied")
    return ifL(ctx.is_before_rel(edge), rules[0] if len(rules) == 1 else andL(*rules),
               **({"name": name} if name else {}))
