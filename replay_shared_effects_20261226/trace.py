"""Run the standard framework replay, recording state fingerprints during each verdict."""
import hashlib
import json
from pathlib import Path
import sys
import importlib.util

here = Path(__file__).parent
if "--before" in sys.argv:
    sys.argv.remove("--before")
    class Snapshot:
        def find_spec(self, fullname, path, target=None):
            file = here / "before" / (fullname.replace(".", "/") + ".py")
            if file.is_file():
                return importlib.util.spec_from_file_location(fullname, file)
    sys.meta_path.insert(0, Snapshot())

from test_regr.JointEmbodiedAgentInterface.utils import framework_replay as runner
from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import EAIExecutor
from test_regr.VLABenchAgentInterface.semantics import PlanSemantics

original = runner.verdict
advance = EAIExecutor.advance
transition = PlanSemantics.grounded_transition
log = None


def fingerprint(state):
    fields = (state.facts.positive, state.facts.negative, state.holdings, state.milestones, state.performed)
    normalized = [sorted(map(repr, entries)) for entries in fields]
    return hashlib.sha256(json.dumps(normalized).encode()).hexdigest()


def eai(self, state, name, args, **kw):
    result = advance(self, state, name, args, **kw)
    if log is not None:
        if name == "left_place_nextto" and tuple(args) == ("sink_82",):
            print("sink placement", state.holdings, {k:v for k,v in result[2].items()
                  if k in {"fact:source_state_known","fact:matching_placement_exists","precondition:source_ready"}})
        log.append([name, list(args), fingerprint(result[0])])
    return result


def vla(self, state, skill, params):
    result = transition(self, state, skill, params)
    if log is not None:
        log.append([skill, params, fingerprint(result[0])])
    return result


def traced(*args, **kw):
    global log
    log = []
    result = original(*args, **kw)
    result["trace"] = log
    log = None
    return result


if __name__ == "__main__":
    EAIExecutor.advance = eai
    PlanSemantics.grounded_transition = vla
    runner.verdict = traced
    runner.main()
