"""Cross-check benchmark scoring tables using direct linear algebra on small grammars."""

import json

import torch

from .benchmark_lookahead import prepare
from .lookahead_experiment import fit, plan_to_tokens, projection, tables


def validate(model, dfa, nested, eos):
    """These projections have at most one pending object, determined by control state."""
    initial, a, b, _ = model
    lookup = tables(model, dfa, nested, eos)
    states = {nested.start_state[0]: nested.start_state}
    pending = [nested.start_state]
    while pending:
        source = pending.pop()
        for label in dfa.alphabet:
            dest = nested.step(source, label)
            control = dfa.step(source[0], label)
            if dest is None:
                assert control is None
                continue
            assert dest[0] == control
            if control not in states:
                states[control] = dest
                pending.append(dest)
            assert states[control] == dest
    assert states.keys() == dfa.states
    h = len(a)
    n = h * len(states)
    rows = {q: slice(i * h, (i + 1) * h) for i, q in enumerate(states)}
    matrix = torch.eye(n, dtype=a.dtype)
    terminal = a.new_zeros(n)
    for (q, label), dest in dfa.transitions.items():
        if label == eos:
            assert dfa.is_accepting(dest)
            terminal[rows[q]] += b[:, label]
        else:
            matrix[rows[q], rows[dest]] -= torch.diag(b[:, label]) @ a
    expected = torch.linalg.solve(matrix, terminal)
    results = {}

    def ranks(values):
        # Every reachable post-observation belief is a row of A because
        # emissions have disjoint support. Check all possible hard masks by
        # comparing the complete order, including the label tie break.
        order = []
        prior = torch.cat([initial[None, :], a])
        for q in states:
            scores = {}
            for (source, label), dest in dfa.transitions.items():
                if source != q:
                    continue
                mass = b[:, label] if label == eos else b[:, label] * (a @ values[rows[dest]])
                scores[label] = (prior @ mass).tolist()
            for i in range(len(prior)):
                order.append(sorted(scores, key=lambda l, i=i, scores=scores: (-scores[l][i], l)))
        return order

    reference_order = ranks(expected)
    for name in ("bounded", "horizonless", "nested"):
        table = lookup[name]
        actual = torch.cat([table.success_vector(states[q] if name == "nested" else q, None) for q in states])
        if name == "bounded":
            truncated = torch.zeros_like(terminal)
            for _ in range(8):
                truncated = terminal + truncated - matrix @ truncated
            torch.testing.assert_close(actual, truncated, atol=1e-12, rtol=0.0)
        else:
            torch.testing.assert_close(actual, expected, atol=1.01e-10, rtol=0.0)
            assert ranks(actual) == reference_order
        results[name] = {
            "start_mass": float(initial @ actual[rows[dfa.start_state]]),
            "max_error_to_infinite": float((actual - expected).abs().max()),
            "iterations": getattr(table, "iterations", 8),
        }
    return results


def main():
    report = {}
    for domain in ("eai", "vlabench"):
        agent, rows, train = prepare("standalone", domain, limit=1)
        v = agent.domain.vocabulary
        dfa, nested, classes = projection(domain, rows, agent)
        if domain == "eai":
            targets = [row["target_action_labels"].tolist() for row in rows]
            targets = [x[: x.index(v.eos_label) + 1] for x in targets]
            splits = [[x for i, x in enumerate(targets) if i % 5 != f] for f in range(5)]
        else:
            splits = [
                [
                    [
                        v.label_for_token(t)
                        for t in plan_to_tokens(
                            row.operation_sequence, row.entities, world=agent.domain.world
                        )
                    ]
                    for row in train
                ]
            ]
        report[domain] = [validate(fit(split, classes), dfa, nested, v.eos_label) for split in splits]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
