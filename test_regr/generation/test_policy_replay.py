import pytest
import torch

from domiknows.generation import DFA, MaskedPolicyReplay, replay_masked_policy


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_parcel_sorting_replay_matches_an_independent_policy_and_its_gradients(device):
    scan, route_a, route_b, finish, unknown = range(5)
    grammar = DFA(
        states=frozenset(("start", "scanned", "routed", "done")),
        alphabet=frozenset(range(5)),
        transitions={
            ("start", scan): "scanned", ("start", route_a): "routed",
            ("scanned", route_a): "routed", ("scanned", route_b): "routed",
            ("routed", finish): "done",
        },
        start_state="start",
        accepting_states=frozenset(("done",)),
    )
    plans = ((scan, route_b, finish), (route_a, finish))
    assert all(grammar.accepts(plan) for plan in plans)
    assert not grammar.accepts((finish, scan, route_b))
    supports = []
    for plan in plans:
        state = grammar.start_state
        for label in plan:
            supports.append(sorted(grammar.allowed_tokens(state), reverse=True))
            state = grammar.step(state, label)
    targets = torch.tensor([label for plan in plans for label in plan], device=device)
    bias = [{scan: 0.25}, {route_b: 0.8, unknown: 100.0}, {}, {}, {}]
    logits = torch.tensor([
        [0.4, 0.2, 12.0, 15.0, 19.0],
        [12.0, -0.4, 0.2, 16.0, 19.0],
        [12.0, 15.0, 16.0, 0.1, 19.0],
        [0.3, 0.6, 12.0, 15.0, 19.0],
        [12.0, 15.0, 16.0, 0.4, 19.0],
    ], device=device, requires_grad=True)

    replay = replay_masked_policy(logits, targets, supports, logit_biases=bias)
    assert isinstance(replay, MaskedPolicyReplay)
    assert replay.chosen_log_probs.device == logits.device
    assert [ids.tolist() for ids in replay.allowed_ids] == supports
    reference = [torch.log_softmax(row[legal] + row.new_tensor([prior.get(i, 0) for i in legal]), dim=0)
                 for row, legal, prior in zip(logits, supports, bias)]
    expected = torch.stack([row[legal.index(label)] for row, legal, label in zip(reference, supports, targets.tolist())])
    torch.testing.assert_close(replay.chosen_log_probs, expected)
    for actual, expected_row in zip(replay.allowed_log_probs, reference):
        torch.testing.assert_close(actual, expected_row)

    # Routing to B is the task objective. Both plans satisfy the grammar.
    advantages = logits.new_tensor([1, 1, 1, -1, -1])
    actual_gradient, = torch.autograd.grad(-(advantages * replay.chosen_log_probs).sum(), logits)
    expected_gradient, = torch.autograd.grad(-(advantages * expected).sum(), logits)
    torch.testing.assert_close(actual_gradient, expected_gradient)
    assert actual_gradient[:, unknown].count_nonzero() == 0
    assert actual_gradient[1, route_b] < 0 < actual_gradient[1, route_a]


@pytest.mark.parametrize(("chosen", "supports", "message"), [
    ([1], [[0, 2]], "outside the legal support"),
    ([1], [[1, 1]], "invalid legal support"),
    ([1], [[1, 3]], "invalid legal support"),
    ([1], [[]], "outside the legal support"),
    ([], [[1]], "each decision"),
])
def test_replay_rejects_invalid_metadata(chosen, supports, message):
    with pytest.raises(ValueError, match=message):
        replay_masked_policy(torch.zeros(1, 3), chosen, supports)


def test_empty_batch_supports_backward():
    logits = torch.empty(0, 3, requires_grad=True)
    replay = replay_masked_policy(logits, [], [])
    assert replay.allowed_log_probs == replay.allowed_ids == ()
    replay.chosen_log_probs.sum().backward()
    assert logits.grad.shape == logits.shape
