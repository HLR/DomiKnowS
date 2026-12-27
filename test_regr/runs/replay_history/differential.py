"""Exercise the changed knowledge directly, independently of visual replay."""
from collections import Counter
import itertools
import json
from pathlib import Path
import subprocess
import sys
import types

from domiknows.generation.dfa.predicate_monitor import PredicateEvent
from domiknows.generation.grounded_facts import FactState, GroundedState
from test_regr.VLABenchAgentInterface.dataset import load_planning_examples
from test_regr.VLABenchAgentInterface.knowledge import physics_lcs, poker_lcs, research_lcs

revision = "a8ec683bd7edd87ee9c63f4e2a16b73f9654ab99"
root = Path("test_regr/VLABenchAgentInterface/data/planning")
directory = Path(__file__).parent
records = []


def previous(module):
    path = Path(module.__file__).resolve().relative_to(Path.cwd()).as_posix()
    name = module.__name__ + "_baseline"
    source = subprocess.check_output(["git", "show", revision + ":" + path])
    old = sys.modules[name] = types.ModuleType(name)
    old.__package__ = module.__package__
    exec(compile(source, revision + ":" + path, "exec"), old.__dict__)
    return old


def record(group, key, pair):
    records.append(dict(group=group, case=key, before=pair[0], after=pair[1]))


def truths(knowledge, event, prefix):
    return [obs.truth for _, obs in knowledge.relay(event) if obs.name.startswith(prefix)]


research = [m.build_research_knowledge() for m in (previous(research_lcs), research_lcs)]
kinds = ("spatial", "temporal", "geometry")
for states in itertools.product((None, False, True), repeat=3):
    facts = {}
    for i, state in enumerate(states):
        for kind in (*kinds, "freshness", "grounding", "robust", "joint", "abstain",
                     "observed", "current", "dependencies_valid", "complete"):
            facts[kind, i] = kinds[i] == kind
        facts["known", i] = state is not None
        facts["holds", i] = state is True
    event = PredicateEvent("research", facts, variable_domains={"r": (0, 1, 2), "h": (), "j": ()})
    pair = [all(truths(k, event, "research__")) for k in research]
    assert pair == [all(states)] * 2, (states, pair)
    record("evidence", states, pair)
print("Evidence", len(records))

physics = [(m, m.build_physics_knowledge()) for m in (previous(physics_lcs), physics_lcs)]
for example in load_planning_examples(root / "PhysicsLaw", observation_mode="metadata-assisted"):
    block = (example.planning_facts or {}).get("physics_selection")
    if not block:
        continue
    for option in block["candidates"]:
        pair = [truths(k, m.physics_event(example.task, block, option), "physics__") for m, k in physics]
        record("physics", [example.episode_id, option], pair)
print("With physics", len(records))

poker = [(m, m.build_poker_knowledge()) for m in (previous(poker_lcs), poker_lcs)]
for i, example in enumerate(load_planning_examples(root / "Complex" / "texas_holdem", observation_mode="metadata-assisted")):
    raw = (example.planning_facts or {}).get("poker_selection")
    if not raw:
        continue
    monitors = [m.PokerMonitor(k, m.parse_poker_selection(raw, str)) for m, k in poker]
    locations = [("at", c["entity"], raw["destination"]) for c in raw["cards"]]
    for absent in [None, *locations]:
        state = GroundedState(facts=FactState(frozenset(locations) - {absent},
                                frozenset([absent] if absent else [])))
        record("poker", [example.episode_id, absent], [m.completion(state)[0].satisfied for m in monitors])
    if i % 10 == 0:
        print("Poker", i + 1)

summary = {}
for group in ("evidence", "physics", "poker"):
    rows = [r for r in records if r["group"] == group]
    summary[group] = dict(cases=len(rows), outcomes=Counter(json.dumps(r["after"]) for r in rows),
                          changes=sum(r["before"] != r["after"] for r in rows))
print(summary)
(directory / "differential.json").write_text(json.dumps(dict(revision=revision, summary=summary, records=records)))
assert all(s["cases"] and not s["changes"] for s in summary.values())
