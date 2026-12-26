from types import SimpleNamespace
import torch
import numpy as np

from domiknows.embodiedAgent.control_learning import phase_objective, policy_state, ProgressWindow
from domiknows.embodiedAgent.quantified import combine, selections
from domiknows.embodiedAgent.completion import certified_choices, CompletionGuide


def test_cardinality_and_distinct_bindings():
    assert list(selections("forn", ["a","b","c"], 2)) == [("a","b"),("a","c"),("b","c")]
    assert not list(selections("forn", ["a"], 2))
    assert combine([[("a",), ("b",)]] * 2)[0] == ("a","b")


def test_verified_detour_keeps_preferred_action():
    a,b,c,d = [type("State", (), {"semantic": SimpleNamespace(pending=None)})() for _ in range(4)]
    policy = SimpleNamespace(is_accepting=lambda s:s is d,
        step=lambda s,t:{(a,0):b,(a,1):c,(b,2):d,(c,0):b}.get((s,t)))
    policy.decision_guide = CompletionGuide(policy, SimpleNamespace(token_for_label=str, eos_label=2),
        lambda s:[(0,2)] if s is a else [])
    assert certified_choices(policy,a,2,torch.tensor([0.,1.,-1.])) == {0,1}
    assert certified_choices(policy,a,1,torch.tensor([0.,1.,-1.])) == {0}


def test_closed_sensor_and_grasp_targets():
    state=torch.zeros(1,1,7)
    assert policy_state(state)[0,0,6] == 1 and state[0,0,6] == 0
    target=torch.zeros(1,2,7)
    target[0,0,6]=1
    target[0,1,0]=.02
    pred=torch.zeros_like(target,requires_grad=True)
    grip,reach=phase_objective(pred,target,state,torch.ones(6)*.02,torch.tensor([[0,1]]))
    (grip+reach).backward()
    assert pred.grad[0,1,0] < 0
    assert pred.grad[0,1,6] > abs(pred.grad[0,0,6])


def test_replan_until_contact_or_progress():
    window=ProgressWindow(2)
    assert not window.observe(0,False)
    assert not window.observe(0,False)
    assert window.observe(0,False)
    assert not window.observe(0,True)
    assert not window.observe(.1,False)
    assert np.allclose(next(window.retries(np.zeros(7),np.ones(7),True))[1],np.ones(7))
