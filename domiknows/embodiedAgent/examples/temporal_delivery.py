"""Run with python -m domiknows.embodiedAgent.examples.temporal_delivery."""
import argparse
from pathlib import Path

from domiknows.embodiedAgent import EmbodiedAgent
from domiknows.embodiedAgent.registry import default_registry, symbolic
from domiknows.generation import DFA, DiscreteHMM


def run_delivery():
    observations = []

    def record(episode, action):
        observed = symbolic(episode, action)
        observations.append(dict(observed))
        return observed

    registry = default_registry().register("executor", "record_delivery", record)
    actions = ("wait", "inspect", "pick", "release")
    agent = EmbodiedAgent.from_config(dict(
        predicates=["holding", "delivered", "clear"],
        actions={"wait": {}, "inspect": {},
                 "pick": {"requires": {"holding": False}, "effects": {"holding": True}},
                 "release": {"requires": {"holding": True},
                             "effects": {"holding": False, "delivered": True}}},
        temporal={"inspect_round": "recursL(did_inspect('op'))",
                  "safe": "alwaysL(ifL(holding('op'), clear('op')))",
                  "unload": "responseL(did_pick('op'), did_release('op'))"},
        goal={"delivered": True}, max_tokens=5, executor="record_delivery",
    ), registry=registry)
    # Require inspection before the first pick. The temporal monitor checks
    # release and clearance even when replaying an externally supplied plan.
    edges = {(s, a): s for s in (0, 1) for a in actions}
    del edges[0, "pick"]
    edges[0, "inspect"] = 1
    dfa = DFA(frozenset({0, 1}), frozenset(actions), edges, 0, frozenset({1}))
    hmm = DiscreteHMM([[.1, .9], [.2, .8]], [[.2, .2, .55, .05], [.1, .1, .4, .4]],
                      [1, 0], symbols=actions)
    with agent.episode(dict(holding=False, delivered=False, clear=True), hmm=hmm, action_dfa=dfa) as ep:
        observations.append(dict(ep.facts))
        plan = ep.plan()
        predicted = ep.product.last_plan
        outcome = ep.execute(plan)
        if outcome.status != "completed":
            raise RuntimeError(outcome.verdict)
        if tuple(ep.product.history[1:]) != predicted or len(observations) != len(plan) + 1:
            raise RuntimeError("The symbolic executor diverged from the proposed product trace")
        from .delivery_replay import trace_delivery
        return trace_delivery(ep, plan, observations, hmm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visualize", type=Path, metavar="HTML", help="Export an offline delivery replay")
    args = parser.parse_args()
    trace = run_delivery()
    for step in trace["steps"]:
        state = step["after"]
        print(step["action"], "DFA", state["dfa"], "pending", state["pending"],
              "next belief", tuple(round(p, 3) for p in state["belief"]))
    print("completed", len(trace["steps"]))
    if args.visualize:
        from .delivery_replay import write_viewer
        write_viewer(args.visualize, trace)
        print(args.visualize.resolve().as_uri())


if __name__ == "__main__":
    main()
