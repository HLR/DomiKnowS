"""Export verified joint transitions from the symbolic delivery example."""
import json
import math
from pathlib import Path

from domiknows.embodiedAgent.execution import NoPlan


def explore_branches(episode, hmm, initial, snapshot, states, *, clearance_probe=False):
    """Solve each legal prefix in isolation. No executor is called during exploration."""
    tree = {}
    queue = [("", initial, ())]
    for path, facts, history in queue:
        with episode.agent.episode(facts, hmm=hmm, action_dfa=episode.product.dfa) as sim:
            product = sim.product
            product.commit(history)
            state = product.state
            current = snapshot(state, facts)
            stop = sim.validate(())
            node = tree[path] = dict(state=current, choices=[], stop=stop.reason, plan=None)
            try:
                node["plan"] = [action["name"] for action in sim.plan()]
            except NoPlan:
                pass
            if current["complete"] or state.steps >= product.budget:
                continue
            for k, action in enumerate(hmm.symbols):
                verdict, projected = sim.transition(dict(name=action, params={}), facts, state.steps, "planning")
                child, failure = product.advance(state, action, projected)
                if not verdict.accepted:
                    failure = verdict.reason
                dfa = product.dfa.step(state.dfa, action)
                event = {**projected, **{"did_" + key: key == action for key in hmm.symbols}}
                monitor = product.program.step(state.temporal, event)
                if monitor is not None and monitor not in states:
                    states.append(monitor)
                emission = hmm.emission_probs[:, k].tolist()
                flow = [[state.belief[i] * emission[i] * p for p in row]
                        for i, row in enumerate(hmm.transition_probs.tolist())]
                p = sum(b * e for b, e in zip(state.belief, emission))
                prediction = [sum(col) / p for col in zip(*flow)]
                target = path + str(k)
                choice = dict(action=action, probability=p, emission=emission, flow=flow,
                              blocked=failure, dfa=dfa, monitor=None if monitor is None else states.index(monitor),
                              prediction=prediction, target=None)
                if failure is None:
                    if any(not math.isclose(x, y, abs_tol=1e-7) for x, y in zip(prediction, child.belief)):
                        raise ValueError("Interactive prediction disagrees with product filter")
                    choice["target"] = target
                    queue.append((target, projected, (*history, child)))
                    if clearance_probe and action == "pick":
                        _, violation = product.advance(state, action, {**projected, "clear": False})
                        choice["unsafe"] = violation
                node["choices"].append(choice)
            total = sum(c["probability"] for c in node["choices"] if not c["blocked"])
            for choice in node["choices"]:
                choice["conditional"] = 0 if choice["blocked"] else choice["probability"] / total
    return tree


def trace_delivery(episode, plan, observations, hmm):
    product = episode.product
    automaton = product.program.automaton
    states = []

    def snapshot(state, facts):
        if state.temporal not in states:
            states.append(state.temporal)
        return dict(belief=state.belief, dfa=state.dfa, monitor=states.index(state.temporal),
                    accepting=state.temporal in automaton.accepting_states,
                    pending=sorted(state.temporal.pending), owed=sorted(state.temporal.owed),
                    roundComplete=state.round_complete, facts=facts,
                    complete=episode.goal(facts) and product.finish(state).accepted,
                    likelihood=math.exp(state.log_probability))

    transitions = hmm.transition_probs.tolist()
    emissions = hmm.emission_probs.tolist()
    steps = []
    for i, action in enumerate(plan):
        before, after = product.history[i:i+2]
        choices = []
        for k, symbol in enumerate(hmm.symbols):
            verdict, projected = episode.transition(dict(name=symbol, params={}), observations[i], i, "planning")
            failure = verdict.reason
            if verdict.accepted:
                child, failure = product.advance(before, symbol, projected)
                if symbol == action["name"] and child != after:
                    raise ValueError("Selected edge disagrees with confirmed product state")
            p = sum(b * row[k] for b, row in zip(before.belief, emissions))
            choices.append(dict(action=symbol, probability=p, blocked=failure))
        allowed_mass = sum(c["probability"] for c in choices if c["blocked"] is None)
        for choice in choices:
            choice["conditional"] = 0 if choice["blocked"] else choice["probability"] / allowed_mass
        k = hmm.symbols.index(action["name"])
        p = choices[k]["probability"]
        flow = [[before.belief[s] * emissions[s][k] * t for t in row]
                for s, row in enumerate(transitions)]
        if not math.isclose(math.exp(after.log_probability - before.log_probability), p, abs_tol=1e-7):
            raise ValueError("Emission probability disagrees with the planner")
        for j, b in enumerate(after.belief):
            if not math.isclose(sum(row[j] for row in flow), p*b, abs_tol=1e-7):
                raise ValueError("Joint transition does not reproduce the next belief")
        steps.append(dict(action=action["name"], before=snapshot(before, observations[i]),
                          after=snapshot(after, observations[i+1]), probability=p, choices=choices,
                          flow=flow, emission=[row[k] for row in emissions]))
    # Keep the executed M numbers, then discover the other monitor states
    # reachable with one action at a time and the example's clear path.
    monitor = []
    for source in states:
        targets = {}
        for action in hmm.symbols:
            facts = {**observations[0], **episode.config["actions"][action].get("effects", {})}
            values = {**facts, **{"did_" + key: key == action for key in hmm.symbols}}
            dest = product.program.step(source, values)
            if dest is not None and dest not in states:
                states.append(dest)
            targets[action] = states.index(dest) if dest is not None else None
        unsafe = {**values, "holding": True, "clear": False}
        if product.program.step(source, unsafe) is not None:
            raise ValueError("Unsafe holding event must fail the clearance rule")
        monitor.append(dict(targets=targets, accepting=source in automaton.accepting_states,
                            pending=sorted(source.pending), owed=sorted(source.owed)))
    dfa = [dict(accepting=product.dfa.is_accepting(source),
                targets={a: product.dfa.step(source, a) for a in hmm.symbols})
           for source in sorted(product.dfa.states)]
    for step in steps:
        for key, graph in (("dfa", dfa), ("monitor", monitor)):
            edge = graph[step["before"][key]]["targets"][step["action"]]
            if edge != step["after"][key]:
                raise ValueError(f"{key} transition disagrees with the product")
    branches = explore_branches(episode, hmm, observations[0], snapshot, states, clearance_probe=True)
    return dict(steps=steps, transitions=transitions, dfa=dfa, monitor=monitor, branches=branches,
                rules=episode.config["temporal"],
                budget=product.budget)


def write_viewer(path, trace):
    template = Path(__file__).with_name("delivery_viewer.html").read_text(encoding="utf-8")
    data = json.dumps(trace, allow_nan=False).replace("<", r"\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("/*DELIVERY*/", data), encoding="utf-8")
