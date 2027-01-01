from types import SimpleNamespace
import numpy as np
from domiknows.embodiedAgent.agent_studio import worker
from domiknows.embodiedAgent.completion import repeats_block, CompletionGuide
from domiknows.embodiedAgent.control_learning import ProgressWindow
from domiknows.embodiedAgent.quantified import bind_scopes, consistent_placements


def test_free_gpu_probe_rejects_reserved_busy_and_unknown(monkeypatch):
    def query(command, **kwargs):
        if "compute-apps" in command[1]:
            return "GPU-b\n"
        return "0,GPU-a,95000,1,0\n1,GPU-b,95000,1,0\n2,GPU-c,95000,12,0\n3,GPU-d,95000,0,1"
    monkeypatch.setattr(worker.subprocess, "check_output", query)
    assert [c["id"] for c in worker.idle_inventory()] == [0]
    monkeypatch.setattr(worker.subprocess, "check_output", lambda *a, **k:"unknown")
    assert worker.idle_inventory() == []


def test_two_scopes_use_independent_grounded_arguments():
    facts={("grabbable","soap"),("pourable","soap"),("washable","dish")}
    clauses=((True,"grab",("x1",)),(True,"wash",("x2",)))
    assert list(bind_scopes(clauses,["soap","dish","bathroom_1"],facts)) == [
        ((True,"grab",("soap",)),(True,"wash",("dish",)))]
    assert not list(bind_scopes(clauses,["soap","bathroom_1"],facts))


def test_pour_prefers_liquid_and_goal_receiver_with_large_scene():
    entities = [f"plate_{i}" for i in range(40)] + ["water_1", "cup_2"]
    clauses = ((True, "pour", ("x1", "x2")), (True, "inside", ("tea_3", "cup_2")))
    candidate = next(bind_scopes(clauses, entities, {("pourable", "water_1")}))
    assert candidate[0] == (True, "pour", ("water_1", "cup_2"))


def test_consistent_assignment_and_cycle_detection():
    pairs=[(True,"inside",(x,y)) for x,y in [("a","u"),("b","v"),("a","v")]]
    assert list(consistent_placements(pairs)) == pairs[:2]
    block=(1,3,2,4,1,5,7,9)
    assert repeats_block(block+block[:-1],9)
    assert not repeats_block(block+block[:-1],10)


def test_periodic_replanning_and_contact():
    policy=ProgressWindow()
    assert sum(policy.observe(0,False) for _ in range(400)) == 25
    old=ProgressWindow(previous=True)
    assert sum(old.observe(0,False) for _ in range(400)) == 392
    current=np.zeros(7)
    assert policy.approach(current,current,"pick")[2] > 0
    policy.observe(0,True)
    assert policy.approach(current,np.ones(7),"pick")[6] == 0
    assert not policy.observe(.1,False,True)
    assert policy.phase == 0 and policy.hold == 0


def test_fair_search_reaches_second_branch():
    import torch
    transitions={(0,0):1,(0,1):2,(1,0):1,(2,0):3,(3,2):4}
    p=SimpleNamespace(is_accepting=lambda s:s==4,step=lambda s,t:transitions.get((s,t)))
    guide=CompletionGuide(p,SimpleNamespace(token_for_label=str,eos_label=2),lambda _:[])
    guide.planner=SimpleNamespace(alternatives=[])
    assert guide.fair_path(0,3,torch.tensor([3.,2.,1.]),None,limit=2)==(1,0,2)
