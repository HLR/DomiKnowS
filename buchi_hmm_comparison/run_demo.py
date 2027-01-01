"""Compare compact generation heads on the same constrained stream task."""
from itertools import product

import torch

from domiknows.generation import (
    BuchiAutomaton, BuchiGenerationHead, DFA, HMMGenerationHead,
    analyze_generation_constraints, constraints_to_dfa_from_graph, product_dfa,
)
from Tasks.simple_hmm_dfa_viz.flow import build_bundle


WIDTH = 5
TAIL = "AC"
TRAIN = ("ACACA", "CACAC", "ABCAC", "ACABC", "BCACA", "CABCA", "AACAC", "CACAA")
TEST = ("ACBCA", "CAACA", "AACBC", "ACAAC")


def valid(word):
    """Independent check of the finite rules and the infinite continuation."""
    stream = word + TAIL
    return (len(word) == WIDTH and set(word) <= set("ABC")
            and word.count("B") <= 1 and "C" in word and "C" in TAIL
            and all(stream[i + 1] == "C" for i, token in enumerate(word) if token == "B"))


def build_task(*, components=None):
    graph, bundle = build_bundle("two")
    vocab = bundle.vocabulary
    rules = constraints_to_dfa_from_graph(graph, bundle, on_unsupported="error")
    a, b, c = map(vocab.label_for_token, "ABC")
    # B creates a pending obligation. Visiting "seen_c" infinitely often
    # enforces recurrence even on streams with no B.
    edges = {("pending", c): {"seen_c"}}
    for state in ("ready", "seen_c"):
        edges[state, a] = {"ready"}
        edges[state, b] = {"pending"}
        edges[state, c] = {"seen_c"}
    machine = BuchiAutomaton({"ready", "pending", "seen_c"}, {a, b, c},
                             edges, "ready", {"seen_c"})
    # The fixed AC tail supplies recurring C and starts with A. For the HMM,
    # the equivalent finite condition is therefore no outstanding B at cutoff.
    finite = DFA(frozenset({0, 1}), frozenset(vocab.alphabet),
                 {(0, a): 0, (0, b): 1, (0, c): 0, (1, c): 0}, 0, frozenset({0}))
    if components is not None:
        for analysis in analyze_generation_constraints(graph, bundle, on_unsupported="error"):
            fragment, = analysis.dfas
            components[analysis.lc_type] = fragment
        components["follow"] = finite
    options = dict(label_count=vocab.label_count,
                   label_to_token_id=[10 + i if i in {a, b, c} else None
                                      for i in range(vocab.label_count)])
    buchi = BuchiGenerationHead(machine, loop=tuple(map(vocab.label_for_token, TAIL)), **options)
    hmm = HMMGenerationHead(state_count=3, pad_size=WIDTH, random_seed=7, **options)
    return vocab, {"Büchi": (buchi, rules), "HMM": (hmm, product_dfa([rules, finite]))}


def check_language(vocab, models):
    """Check equivalence before training and collect a shared next-label mask."""
    buchi, rules = models["Büchi"]
    buchi_dfa = buchi.generation_dfa(rules)
    _, hmm_dfa = models["HMM"]
    choices = {}
    count = 0
    for symbols in product("ABC", repeat=WIDTH):
        word = "".join(symbols)
        labels = tuple(map(vocab.label_for_token, word))
        expected = valid(word)
        if buchi_dfa.accepts(labels) != expected or hmm_dfa.accepts(labels) != expected:
            raise AssertionError(f"Different feasible languages at {word}")
        if expected:
            count += 1
            for i, label in enumerate(labels):
                choices.setdefault(labels[:i], set()).add(label)
    return count, choices


def batch(words, vocab, choices):
    rows = [tuple(map(vocab.label_for_token, word)) for word in words]
    allowed = torch.zeros(len(rows), WIDTH, vocab.label_count, dtype=torch.bool)
    for i, row in enumerate(rows):
        for j in range(WIDTH):
            allowed[i, j, list(choices[row[:j]])] = True
    return torch.tensor(rows), allowed


def nll(head, labels, allowed):
    # Normalize both heads over exactly the continuations available at decode time.
    scores = head.sequence_log_probs(labels).masked_fill(~allowed, -torch.inf)
    return -scores.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).mean()


def compare(steps=40, samples=16, *, traces=None):
    components = {} if traces is not None else None
    vocab, models = build_task(components=components)
    count, choices = check_language(vocab, models)
    train = batch(TRAIN, vocab, choices)
    test = batch(TEST, vocab, choices)
    rows = {}
    for name, (head, dfa) in models.items():
        optimizer = torch.optim.Adam(head.parameters(), lr=0.1)
        for _ in range(steps):
            optimizer.zero_grad()
            loss = nll(head, *train)
            loss.backward()
            optimizer.step()

        head.eval()
        with torch.no_grad():
            options = dict(vocabulary=vocab, prompt_ids=[99], dfa=dfa, max_new_tokens=WIDTH)
            results = [head.greedy_label_inference(**options)]
            for seed in range(samples):
                rng = torch.Generator().manual_seed(seed)
                results.append(head.sample_label_inference(**options, generator=rng))
            words = ["".join(map(vocab.token_for_label, result.labels)) for result in results]
            passed = [result.accepted and valid(word) for result, word in zip(results, words)]
            if not all(passed):
                raise AssertionError(f"{name} produced an invalid stream prefix {words[passed.index(False)]}")
            if traces is not None:
                from .visualization import trace_results
                traces[name] = trace_results(head, dfa, vocab, results, choices, components)
            rows[name] = dict(greedy=words[0], samples=words[1:], nll=nll(head, *test).item(),
                              valid_samples=sum(passed[1:]),
                              parameters=sum(p.numel() for p in head.parameters()))
    return count, rows


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visualize", type=Path, metavar="HTML", help="Write an offline step-by-step replay")
    args = parser.parse_args()
    torch.set_num_threads(1)
    traces = {} if args.visualize else None
    count, rows = compare(traces=traces)
    if args.visualize:
        from .visualization import write_viewer
        write_viewer(args.visualize, traces, count, TAIL)
        print(args.visualize.resolve().as_uri())
    print(f"Both heads accept the same {count}/{3 ** WIDTH} prefixes before ({TAIL})^omega.")
    print("Head    Params   Test NLL/token   Greedy   Valid   Unique   First 4 samples")
    for name, row in rows.items():
        samples = row["samples"]
        print(f"{name:<7} {row['parameters']:>6}   {row['nll']:>14.3f}   {row['greedy']}    "
              f"{row['valid_samples']}/{len(samples)}   {len(set(samples)):>6}   {' '.join(samples[:4])}")


if __name__ == "__main__":
    main()
