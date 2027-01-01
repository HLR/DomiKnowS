"""Replay the exact greedy and sampled sequences from the comparison."""
import json
import math
from pathlib import Path

import torch

from domiknows.generation import BuchiGenerationHead, product_dfa


def constraint_graph(dfa, alphabet):
    """Number reachable states in BFS order and complete missing edges with a sink."""
    nodes = [dfa.start_state]
    targets = []
    for source in nodes:
        row = []
        for symbol in alphabet:
            dest = None if source is None else dfa.step(source, symbol)
            if dest not in nodes:
                nodes.append(dest)
            row.append(nodes.index(dest))
        targets.append(row)
    return dict(targets=targets, accepting=[dfa.is_accepting(s) for s in nodes]), nodes


def product_graph(head, components, alphabet):
    """Keep the original DFA coordinates visible, even when decoding uses minimization."""
    buchi = isinstance(head, BuchiGenerationHead)
    third = head.prefix_dfa if buchi else components["follow"]
    policy = product_dfa([components["atMostAL"], components["atLeastAL"], third])
    states = [policy.start_state]
    nodes = []
    for state in states:
        b_count, seen_c, control = state
        if buchi:
            # Each reachable subset is a singleton in this deterministic example.
            control, = control
        targets = []
        for symbol in alphabet:
            dest = policy.step(state, symbol)
            if dest is None or not policy.can_reach_accepting(dest):
                targets.append(None)
                continue
            if dest not in states:
                states.append(dest)
            targets.append(states.index(dest))
        nodes.append(dict(b=b_count, c=seen_c, control=control, targets=targets,
                          accepting=policy.is_accepting(state)))
    return nodes


def trace_results(head, dfa, vocab, results, choices, components):
    buchi = isinstance(head, BuchiGenerationHead)
    policy = head.generation_dfa(dfa) if buchi else dfa
    alphabet = list(map(vocab.label_for_token, "ABC"))
    fragments = {key: constraint_graph(rule, alphabet) for key, rule in components.items()}
    product = product_graph(head, components, alphabet)
    runs = []
    for result in results:
        steps = []
        state = policy.start_state
        joint = 0
        states = {key: rule.start_state for key, rule in components.items()}
        if buchi:
            node = head.automaton.start_state
            native = head.prefix_dfa.start_state
        else:
            belief = head.initial_probs
        for i, label in enumerate(result.labels):
            prefix = tuple(result.labels[:i])
            remaining = len(result.labels) - i - 1
            allowed = policy.allowed_tokens(state, remaining_steps=remaining)
            if allowed != choices[prefix]:
                raise AssertionError(f"Decoder and exhaustive choices disagree at {prefix}")
            prompt_length = len(result.token_ids) - len(result.labels)
            ids = result.token_ids[:prompt_length + i]
            logits = head.next_label_logits(ids, prompt_length=prompt_length) if buchi else head.next_label_logits(ids)
            mask = torch.zeros_like(logits, dtype=torch.bool)
            mask[list(allowed)] = True
            probs = logits.masked_fill(~mask, -torch.inf).softmax(-1)
            if not math.isclose(probs[label].item(), math.exp(result.scores[i]), abs_tol=1e-6):
                raise AssertionError("Replay does not match the decoder score")
            # Compare over the same three emittable symbols. The Büchi head
            # already removes undefined transitions in next_label_logits.
            raw = head.label_logits if buchi else logits
            step = dict(token=vocab.token_for_label(label), probs=probs[alphabet].tolist(),
                        raw=raw[alphabet].softmax(-1).tolist(),
                        head=logits[alphabet].softmax(-1).tolist(),
                        allowed=mask[alphabet].tolist(), rules={})
            intersection = set(alphabet)
            for key, rule in components.items():
                source = states[key]
                dest = rule.step(source, label)
                permitted = set(alphabet) & rule.allowed_tokens(source, remaining_steps=remaining)
                if buchi and key == "follow":
                    if permitted != head.prefix_dfa.allowed_tokens(native, remaining_steps=remaining):
                        raise AssertionError("Fixed-tail projection disagrees with the Büchi head")
                    native = head.prefix_dfa.step(native, label)
                intersection &= permitted
                _, nodes = fragments[key]
                step["rules"][key] = dict(source=nodes.index(source), dest=nodes.index(dest),
                                          allowed=[s in permitted for s in alphabet])
                states[key] = dest
            if allowed != intersection:
                raise AssertionError("Component masks disagree with the product on this task")
            dest = product[joint]["targets"][alphabet.index(label)]
            if dest is None:
                raise AssertionError("Selected transition leaves the productive product")
            step["product"] = dict(source=joint, dest=dest)
            joint = dest
            if buchi:
                # This task's automaton is deterministic.
                before = node
                node, = head.automaton.step(node, label)
                step.update(before=before, after=node)
            else:
                posterior = belief * head.emission_probs[:, label]
                posterior = posterior / posterior.sum()
                step.update(before=belief.tolist(), after=posterior.tolist())
                # Joint mass of choosing this token AND moving from S_i to S_j,
                # before conditioning on the sampled token. Rows sum to P(token, S_i).
                flow = probs[label] * posterior[:, None] * head.transition_probs
                step["product"]["flow"] = flow.tolist()
                belief = posterior @ head.transition_probs
                step.update(prediction=belief.tolist())
            state = policy.step(state, label)
            steps.append(step)
        runs.append(steps)
    if buchi:
        graph = dict(start=head.automaton.start_state,
                     accepting=sorted(head.automaton.accepting_states),
                     edges=[(src, vocab.token_for_label(symbol), dst)
                            for (src, symbol), targets in head.automaton.transitions.items()
                            for dst in targets])
    else:
        graph = dict(transition=head.transition_probs.tolist(),
                     emission=head.emission_probs[:, alphabet].tolist())
    graph["constraints"] = {key: spec for key, (spec, _) in fragments.items()}
    graph["product"] = product
    return dict(runs=runs, graph=graph)


def write_viewer(path, traces, count, tail):
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    data = json.dumps(dict(runs={name: trace["runs"] for name, trace in traces.items()},
                           graphs={name: trace["graph"] for name, trace in traces.items()},
                           count=count, tail=tail), allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("/*TRACE_DATA*/", data), encoding="utf-8")
