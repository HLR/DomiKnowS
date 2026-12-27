"""Run the standard framework replay, recording state fingerprints during each verdict."""
import hashlib
import json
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
    import sys
    if "--partial" in sys.argv:
        from test_regr.EmbodiedAgentInterface.observed_reward import BINARY_FLUENTS
        sys.argv.remove("--partial")
        original_context = runner.planner_context

        def partial_context(domain, row):
            context = original_context(domain, row)
            return dict(context, closed_world_predicates=BINARY_FLUENTS) if domain == "eai" else context

        runner.planner_context = partial_context
    if "--both-profiles" in sys.argv:
        from pathlib import Path
        from test_regr.EmbodiedAgentInterface.observed_reward import BINARY_FLUENTS
        sys.argv.remove("--both-profiles")
        mode, output = sys.argv[1:3]
        assert output.endswith("eai_final.jsonl")
        original_context = runner.planner_context
        def identified(domain, row):
            global task_id
            task_id = row["task_id"]
            return original_context(domain, row)
        runner.planner_context = identified
        with Path(output.replace("_final.jsonl", ".jsonl")).open("w", encoding="utf8") as partial:
            def paired(agent, observation, labels, **resources):
                result = traced(agent, observation, labels, **resources)
                alternate = traced(agent, dict(observation, closed_world_predicates=BINARY_FLUENTS),
                                   labels, **resources)
                print(json.dumps(dict(task_id=task_id, mode=mode, **alternate)), file=partial)
                return result
            runner.verdict = paired
            runner.main()
    else:
        runner.main()
