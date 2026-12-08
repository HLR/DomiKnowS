import pytest
import torch

from domiknows.generation.dfa.core import DFA
from domiknows.generation.dfa.device_table import DeviceDFATable


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_batched_device_dfa_matches_explicit_syntax_and_completion(device):
    source = DFA(frozenset("abcdf"), frozenset(range(4)), {
        ("a", 0): "b", ("a", 1): "c", ("a", 2): "d", ("a", 3): "f",
        ("b", 0): "f", ("c", 0): "c", ("d", 0): "f", ("f", 0): "f",
    }, "a", frozenset("f"), frozenset("d"))
    blocked = {3}
    reference = DFA(source.states, source.alphabet - blocked,
                    {key: value for key, value in source.transitions.items() if key[1] not in blocked},
                    source.start_state, source.accepting_states, source.dead_states)
    table = DeviceDFATable(source, 4, device, blocked=blocked)
    states = ["a", "b", "c", "d", "f"]
    state_ids = torch.tensor([table.state_ids[state] for state in states], device=device)
    for budget in (None, -1, 0, 1, 2, 100):
        expected = [reference.allowed_tokens(state, budget) for state in states]
        got = [set(mask.nonzero().flatten().tolist()) for mask in table.allowed_mask(state_ids, budget)]
        assert got == expected
        assert [table.has_allowed(state, budget) for state in states] == [bool(row) for row in expected]
    budgets = torch.tensor([1, 0, 2, -1, 100], device=device)
    masks = table.allowed_mask(state_ids, budgets)
    assert [set(row.nonzero().flatten().tolist()) for row in masks] == [
        reference.allowed_tokens(state, budget) for state, budget in zip(states, budgets.tolist())
    ]
    assert table.advance(state_ids, torch.tensor([0, 0, 0, 1, 0], device=device)).tolist() == [
        table.state_ids["b"], table.state_ids["f"], table.state_ids["c"], 0, table.state_ids["f"],
    ]
    assert table.advance(state_ids[0], torch.tensor(2, device=device)).item() == table.state_ids["d"]


def test_vlabench_request_grammar_cache_keeps_scene_facts_fresh():
    from test_regr.VLABenchAgentInterface.generation_runtime import bind_vlabench_contextual_dfa
    from test_regr.VLABenchAgentInterface.training import build_constraint_runtime

    runtime = build_constraint_runtime(max_entities=3, max_operations=2, name_prefix="grammar_cache")
    def bind(held):
        return bind_vlabench_contextual_dfa(runtime.dfa, runtime.vocabulary, {
            "entities": ("apple", "pear", "bowl"),
            "planning_facts": {"initial_state": {"held": {"right": held}}},
        })

    apple, pear = bind("apple"), bind("pear")
    assert apple.base_dfa is pear.base_dfa
    assert apple.base_dfa is not runtime.dfa
    assert apple.adapter is not pear.adapter
    assert apple.adapter.requirements.planning.initial.holdings == (("right", "apple"),)
    assert pear.adapter.requirements.planning.initial.holdings == (("right", "pear"),)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_joint_sampling_uses_the_same_support_with_a_device_grammar():
    from types import SimpleNamespace

    from domiknows.generation.dfa.productive import DFACompletionBounds
    from test_regr.JointEmbodiedAgentInterface.test.test_joint_pipeline import make_planner
    from test_regr.VLABenchAgentInterface.generation_runtime import ObservationPlanGrammar
    from test_regr.VLABenchAgentInterface.training import build_constraint_runtime

    runtime = build_constraint_runtime(max_entities=3, max_operations=2, name_prefix="cuda_syntax")
    grammar = ObservationPlanGrammar(runtime.dfa, runtime.vocabulary, {0, 1},
                                     completion_bound=DFACompletionBounds.from_dfa(runtime.dfa))
    planner = make_planner(SimpleNamespace(eai_vocabulary=runtime.vocabulary,
                                           vlabench_vocabulary=runtime.vocabulary)).to("cuda").eval()
    context = {"instruction": "Pick the apple.", "entity_table": ("apple", "bowl")}
    traces = []
    with torch.no_grad():
        for enabled in (False, True):
            planner.sampling_device_grammar = enabled
            trace = []
            labels, logprob = planner.sample_labels("vlabench", context, grammar, max_steps=11,
                                                     deterministic=True, policy_trace=trace)
            traces.append((labels, logprob, trace))
    assert traces[0][0] == traces[1][0]
    torch.testing.assert_close(traces[0][1], traces[1][1])
    assert traces[0][2] == traces[1][2]
    assert grammar._device_tables
