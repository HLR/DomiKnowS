"""Token-level paired experiment. The episode monitor remains the hard policy."""

import itertools
import json
import time
from collections import Counter

import torch

from domiknows.generation.applications.hmm_dfa_decoder import HMMDFAStaticLookahead
from domiknows.generation.applications.horizonless import build_horizonless
from domiknows.generation.dfa.core import DFA
from domiknows.generation.dfa.stop_policy import StopPolicy
from domiknows.generation.pushdown import NestedConstraint
from test_regr.EmbodiedAgentInterface.reward import evaluate_goal_satisfaction
from test_regr.VLABenchAgentInterface.plan_codec import labels_to_plan, plan_to_tokens
from test_regr.VLABenchAgentInterface.planning_metrics import (
    score_planning_metrics,
    strict_plan_match,
)

from .framework_replay import planner_context, settings


def projection(domain, rows, agent):
    """Finite action syntax, independent of episode-specific semantic state."""
    v = agent.domain.vocabulary
    label = v.label_for_token
    edges = {(1, v.eos_label): 2}
    classes = {v.eos_label: "end"}
    calls, returns = {}, {}
    if domain == "eai":
        from test_regr.EmbodiedAgentInterface.utils.world_domain import ACTION_SPECS

        needs = {t for t, spec in ACTION_SPECS.items() if spec.min_args}
        edges[4, v.eos_label] = 2
        for t in settings.action_tokens_from_examples(rows):
            l = label(t)
            classes[l] = ("action", t in needs)
            edges[0, l] = edges[1, l] = edges[4, l] = 3 if t in needs else 1
            if t in needs:
                calls[l] = "entity"
        for t in settings.object_tokens_from_examples(rows):
            l = label(t)
            edges[3, l] = 4
            edges[4, l] = 1
            classes[l] = returns[l] = "entity"
    else:
        world = agent.domain.world
        for t in v.tokens:
            l = label(t)
            if t.startswith("skill:"):
                required = len(world.skill_arguments[t[6:]])
                classes[l] = ("skill", required)
                edges[0, l] = edges[1, l] = 3 if required else 1
            elif t.startswith("arg:"):
                classes[l] = "role"
                edges[1, l] = edges[3, l] = 4
                calls[l] = "entity"
            elif t.startswith("obj:"):
                edges[4, l] = 1
                classes[l] = returns[l] = "entity"
    dfa = DFA(frozenset(edges.values()) | {0}, frozenset(classes), edges, 0, frozenset({2}))
    nested = NestedConstraint(calls, returns).compile(
        dfa, v.eos_label, return_states={3} if domain == "eai" else None
    )
    return dfa, nested, classes


def fit(sequences, classes):
    """Smoothed HMM with a hidden token type and within-type emissions."""
    types = list(dict.fromkeys(classes.values()))
    ids = {l: types.index(t) for l, t in classes.items()}
    h = len(types)
    a = torch.full((h, h), 0.1, dtype=torch.float64)
    b = a.new_zeros(h, max(ids) + 1)
    initial = a.new_full((h,), 0.1)
    for l, i in ids.items():
        b[i, l] = 0.1
    tokens, pairs = Counter(), Counter()
    for seq in sequences:
        initial[ids[seq[0]]] += 1
        tokens.update(seq)
        pairs.update((ids[x], ids[y]) for x, y in itertools.pairwise(seq))
    for l, count in tokens.items():
        b[ids[l], l] += count
    for pair, count in pairs.items():
        a[pair] += count
    return (initial / initial.sum(), a / a.sum(1, keepdim=True), b / b.sum(1, keepdim=True), ids)


def tables(model, dfa, nested, eos):
    _, a, b, _ = model
    policy = StopPolicy()
    bounded = HMMDFAStaticLookahead(
        a,
        b,
        policy,
        eos,
        8,
        lambda q, d: [(l, j) for (i, l), j in dfa.transitions.items() if i == q],
        dfa.is_accepting,
    )
    return {
        "immediate": None,
        "bounded": bounded,
        "horizonless": build_horizonless(a, b, dfa, eos, policy=policy),
        "nested": build_horizonless(a, b, nested, eos, policy=policy),
    }


def decode(policy, model, machine, table, eos, budget, cache, ranking, detect_loop=False):
    initial, a, b, ids = model
    state, q, previous, prefix = policy.start_state, machine.start_state, None, ()
    for remaining in reversed(range(budget)):
        depth = min(8, remaining) if isinstance(table, HMMDFAStaticLookahead) else None
        key = (id(machine), id(table), previous, q, depth)
        if key not in ranking:
            belief = initial if previous is None else a[previous]
            scores = []
            for l in machine.alphabet:
                dest = machine.step(q, l)
                if dest is None:
                    continue
                # Disjoint emission supports give posterior A[type(label)].
                future = 1.0
                if table is not None and l != eos:
                    future = float(a[ids[l]] @ table.success_vector(dest, depth))
                mass = float(belief[ids[l]] * b[ids[l], l])
                scores.append((-mass * max(future, 1e-300), l, dest))
            ranking[key] = sorted(scores)
        if prefix not in cache:
            cache[prefix] = {}
        transitions = cache[prefix]
        for _, l, dest in ranking[key]:
            if l not in transitions:
                transitions[l] = policy.step(state, l)
            successor = transitions[l]
            if successor is not None and (l != eos or policy.is_accepting(successor)):
                break
        else:
            return prefix, "dead_end"
        prefix += (l,)
        state, q, previous = successor, dest, ids[l]
        if l == eos:
            return prefix, "accepted"
        if detect_loop and len(prefix) >= 6 and prefix[-6:] == prefix[-2:] * 3:
            return prefix, "repeat"
    return prefix, "cap"


def run(args, agent, rows, train):
    start = time.perf_counter()
    domain = args.domain
    v = agent.domain.vocabulary
    eos = v.eos_label
    dfa, nested, classes = projection(domain, rows, agent)

    def labels(row):
        if domain == "eai":
            seq = row["target_action_labels"].tolist()
            return tuple(seq[: seq.index(eos) + 1])
        return tuple(
            v.label_for_token(t)
            for t in plan_to_tokens(row.operation_sequence, row.entities, world=agent.domain.world)
        )

    targets = [labels(row) for row in rows]
    print("syntax coverage", sum(nested.accepts(x) for x in targets), len(rows), flush=True)
    folds = 5 if domain == "eai" else 1
    budget = max(map(len, targets)) if domain == "eai" else 61
    models = []
    for fold in range(folds):
        data = (
            [x for i, x in enumerate(targets) if i % folds != fold]
            if train is None
            else [labels(row) for row in train]
        )
        model = fit(data, classes)
        lookup = tables(model, dfa, nested, eos)
        models.append((model, lookup, {}))
        print(
            "fold",
            fold,
            "train",
            len(data),
            "iterations",
            lookup["horizonless"].iterations,
            lookup["nested"].iterations,
            flush=True,
        )
    totals = {name: Counter() for name in lookup}
    with args.output.open("w", encoding="utf8") as out:
        for i, row in enumerate(rows[: args.limit]):
            model, lookup, ranking = models[i % folds]
            context = planner_context(domain, row)
            cache, metrics, results = {}, {}, {}
            with agent.episode(context) as episode:
                policy = episode.policy
                guide = getattr(policy, "decision_guide", None) if domain == "eai" else None
                fallback = None
                for name, table in lookup.items():
                    seq, status = decode(
                        policy,
                        model,
                        nested if name == "nested" else dfa,
                        table,
                        eos,
                        budget,
                        cache,
                        ranking,
                        domain == "eai",
                    )
                    raw = {"raw_labels": seq, "raw_status": status}
                    if status != "accepted" and guide is not None:
                        if fallback is None:
                            fallback = tuple(guide.witness(policy.start_state, budget) or ())
                        if fallback and nested.accepts(fallback) and policy.accepts(fallback):
                            seq, status = fallback, "accepted"
                    ok = status == "accepted"
                    if seq not in metrics:
                        success, pm = False, 0.0
                        if ok and domain == "eai":
                            success = bool(
                                evaluate_goal_satisfaction(seq, row, v, policy=policy)["is_success"]
                            )
                        elif ok:
                            plan = labels_to_plan(seq, v)
                            success = bool(
                                strict_plan_match(plan, row.operation_sequence, entity_table=row.entities)
                            )
                            pm = (
                                score_planning_metrics(
                                    plan, row.operation_sequence, row.dependency, entity_table=row.entities
                                )["PM"]
                                / 100.0
                            )
                        metrics[seq] = {"success": success, "pm": pm, "exact": seq == targets[i]}
                    results[name] = dict(labels=seq, status=status, **raw, **metrics[seq])
                    totals[name].update(accepted=ok, **metrics[seq])
            identifier = row["task_id"] if domain == "eai" else row.episode_id
            print(
                json.dumps({"id": identifier, "mode": args.mode, "domain": domain, "results": results}),
                file=out,
            )
            if i < 2 or (i + 1) % 100 == 0:
                out.flush()
                print(i + 1, round(time.perf_counter() - start, 1), totals["bounded"], flush=True)
    print(totals, time.perf_counter() - start)
