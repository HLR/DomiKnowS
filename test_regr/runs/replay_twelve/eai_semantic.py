"""Differential replay of signed EAI effects with synthetic observed and legacy states."""
import itertools
import json
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
from test_regr.EmbodiedAgentInterface.utils import effect_runtime as current
from test_regr.EmbodiedAgentInterface.utils.world_domain import ACTION_SPECS

root = Path(__file__).parent
# Load the original declarations and simulator with their original relative imports.
for name in ("effect_runtime",):
    full = current.__package__ + "._before_" + name
    module = type(sys)(full)
    module.__package__ = current.__package__
    sys.modules[full] = module
    path = (root/"original/test_regr/EmbodiedAgentInterface/utils") / (name + ".py")
    code = path.read_text()
    exec(compile(code, str(path), "exec"), module.__dict__)
old = module

def execute(runtime):
    held = {"left": left, "right": right}
    try:
        result = runtime.apply_event_effects(SimpleNamespace(name=name, args=args), state, held, goals,
                                             program=runtime.state_effect_program(include_legacy=legacy))
        return sorted(result), held
    except ValueError:
        return "conflict"

changes = []
counts = Counter()
for name, legacy, (left,right), args in itertools.product(
        ACTION_SPECS, (False,True), [(None,None),("cup",None),(None,"book"),("cup","book"),("book","cup")],
        [(),("cup",),("box",),("lid","box"),("room_floor_1",)]):
    goals = {("onfloor","cup","room_floor_1"), ("inside","book","box")} if legacy else set()
    state = {("dusty","cup"),("stained","cup"),("closed","box"),("not_open","box"),
             ("inside","cup","bin"),("ontop","book","table"),("pourable","cup")}
    if left:
        state.add(("holds_lh","character",left))
    if right:
        state.add(("holds_rh","character",right))
    a,b = execute(old), execute(current)
    counts["cases"] += 1
    if a != b:
        assert args and args[0]=="cup", (name,args,a,b)
        assert any(len(f)==3 and f[1:]==("cup","cup") for f in a[0])
        assert not any(len(f)==3 and f[1:]==("cup","cup") for f in b[0])
        assert b[1] == dict(left=left,right=right)
        changes.append(dict(name=name,legacy=legacy,held=[left,right],args=args,before=a,after=b))
        counts[name] += 1
print(counts, len(changes))
(root/"eai_semantic.json").write_text(json.dumps(dict(counts=counts,changes=changes),indent=2))
