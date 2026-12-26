"""Paired LC checks using the pre-generalization sources and identical inputs."""
from collections import Counter
import itertools
import json
from pathlib import Path
import subprocess
import sys
import types

from domiknows.generation.grounded_facts import FactState, GroundedState
from domiknows.generation.grounded import Operation
from test_regr.VLABenchAgentInterface import articulation
from test_regr.VLABenchAgentInterface.knowledge import complex_lcs
from test_regr.VLABenchAgentInterface.official import selection_graph

revision = "a8ec683bd7edd87ee9c63f4e2a16b73f9654ab99"
directory = Path(__file__).parent
results = Counter()
differences = []


def previous(module):
    path = Path(module.__file__).resolve().relative_to(Path.cwd()).as_posix()
    name = module.__name__ + "_baseline"
    source = subprocess.check_output(["git", "show", revision + ":" + path])
    old = sys.modules[name] = types.ModuleType(name)
    old.__package__ = module.__package__
    exec(compile(source, revision + ":" + path, "exec"), old.__dict__)
    return old


def check(group, case, before, after):
    results[group] += 1
    if before != after:
        differences.append(dict(group=group, case=str(case), before=before, after=after))


graphs = [m.build_selection_graph("ordinal_" + str(i)) for i, m in
          enumerate((previous(selection_graph), selection_graph))]
for n in range(1, 9):
    tags = tuple(range(n + 1))
    members = tags[:-1]
    for k, reverse, tie, prop in itertools.product(range(1, 9), (False, True), (False, True), (False, True)):
        edges = [(x, y) for x in tags for y in tags if (x > y if reverse else x < y)
                 and (not tie or {x, y} != {0, 1})]
        check("ordinal", (n, k, reverse, tie, prop),
              *(g.admitted(tags, k, members, edges, prop, tags[::2]) for g in graphs))
print(results)

art = [(m, m.build_articulation_knowledge()) for m in (previous(articulation), articulation)]
requirements = tuple((k, ("fact", k), k != "book_outside") for k in articulation.KINDS)
monitors = [m.ArticulationMonitor(k, (), requirements) for m, k in art]
for states in itertools.product((True, False, None), repeat=4):
    state = GroundedState(facts=FactState(*(frozenset(r[1] for r, v in zip(requirements, states) if v is truth)
                                            for truth in (True, False))))
    check("articulation", states, *(m.completion(state)[0].satisfied for m in monitors))
print(results)

modules = [(m, m.build_complex_knowledge()) for m in (previous(complex_lcs), complex_lcs)]
# Each fixture lists concrete role bindings, independent history atoms and final observations.
scenes = [
    ("cook_dishes", dict(ingredient=["a","b"], plate=["p"]),
     [("place","a","p"), ("place","b","p")], [("at","a","p"), ("at","b","p")]),
    ("book_rearrange", dict(book=["a","b"], shelf=["s"]),
     [("pick","a",None), ("push","a","s"), ("pick","b",None), ("push","b","s")],
     [("pushed_to","a","s"), ("pushed_to","b","s")]),
    ("take_chemistry_experiment", dict(reagent=["a","b"], flask=["f"], table=["t"]),
     [(skill,x,y) for x in ("a","b") for skill,y in (("pour","f"),("place","t"))],
     [(rel,x,y) for x in ("a","b") for rel,y in (("poured_into","f"),("at","t"))]),
    ("hammer_nail_and_hang_picture", dict(hammer=["h","h2"], nail=["n"], counter=["c"], painting=["p"]),
     [("pick","h",None), ("push","h","n"), ("place","h","c"), ("pick","p",None), ("push","p","n")],
     [("at","h","c"), ("at","h2","c"), ("pushed_to","p","n")]),
]


def completion_status(monitor, state):
    checks = monitor.completion(state)
    def status(history):
        values = [o.truth for c in checks for o in c.requirements
                  if (o.name.endswith(("__history", "__placed", "__shelved", "__poured", "__steps_done"))) == history]
        return "absent" if not values else False if False in values else None if None in values else True
    return status(True), status(False)


for task, roles, actions, goals in scenes:
    for reverse in ((True, False) if task == "book_rearrange" else (False,)):
        block = dict(roles=roles, books_keyed=True, years={"a": 1, "b": 2}, asks_reverse=reverse)
        monitors = [m.ComplexMonitor(k, task, block) for m, k in modules]
        entities = [*itertools.chain.from_iterable(roles.values()), "other"]
        operations = [Operation("pick", x) for x in entities]
        operations += [Operation(a,x,y) for a in ("place","push","pour") for x in entities
                       for y in entities + [None]]
        for mask in range(1 << len(actions)):
            history = frozenset(a for i, a in enumerate(actions) if mask & (1 << i))
            state = GroundedState(performed=history)
            for op in operations:
                checks = [sorted(c.family for c in m.operation(state, op) if c.satisfied is False) for m in monitors]
                check("operation", (task,reverse,mask,op), *checks)
            for truth in itertools.product((True, False, None), repeat=len(goals)):
                facts = FactState(*(frozenset(g for g,v in zip(goals,truth) if v is t) for t in (True,False)))
                end = GroundedState(performed=history, facts=facts)
                check("completion", (task,reverse,mask,truth), *(completion_status(m,end) for m in monitors))
        print(task, results, len(differences))
summary = dict(revision=revision, cases=results, total=sum(results.values()), differences=differences)
(directory / "semantic.json").write_text(json.dumps(summary, indent=2))
assert not differences, differences[:2]
