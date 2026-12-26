"""Exercise the actual callers and selectively remove one LC for each review pattern."""
from dataclasses import replace
from itertools import product

import pytest

from domiknows.embodiedAgent.guidance import physically_possible
from domiknows.embodiedAgent.obligations import ablate, witness_index, resolve
from domiknows.generation.grounded_facts import (
    FactState, GroundedState, Operation, PlanningFacts, SelectionRequirement,
)
from test_regr.EmbodiedAgentInterface.test.test_grounded_constraints import (
    ENTITIES, EAIExecutor, build_eai_world_graph, encode, policy_for, verify, _ActionEvent,
)
from test_regr.EmbodiedAgentInterface.utils.effect_runtime import pour_source


def status(checks, family):
    return next(c.satisfied for c in checks if c.family == family)


def test_28_self_pour_dfa_graph_and_state():
    world = build_eai_world_graph("test_distinct", include_default_constraints=True)
    facts = {"initial_state": {"held": {"left": "cup", "right": None}},
             "entity_properties": {"cup": {"pourable": True}}}
    def allowed(dest):
        policy, vocab = policy_for(world, facts)
        return policy.accepts(encode(vocab, ("pour", dest)))
    assert not allowed("cup")
    assert allowed("bowl")
    assert not verify(world, facts, [_ActionEvent("pour", ("cup",))])
    executor = EAIExecutor(world, {"planning_facts": facts}, ENTITIES)
    state = executor.planning.initial
    assert executor.advance(state, "pour", ("cup",))[0] == state
    with ablate("distinct"):
        assert allowed("cup")
    assert not allowed("cup")


def test_29_preference():
    facts = {("holds_lh","character","cup"), ("holds_rh","character","book"), ("pourable","cup")}
    assert pour_source(facts,"bowl") == "cup"
    assert pour_source(facts,"cup") == "book"
    with ablate("outranks"):
        assert pour_source(facts,"bowl") == "book"


def test_30_release():
    state = GroundedState(holdings=(("left",None),("right","cup")))
    assert not physically_possible("cup","left",state,release=True,placed=(("left","cup"),))
    with ablate("release_allowed"):
        assert physically_possible("cup","left",state,release=True)


def test_31_access():
    state = GroundedState(FactState(frozenset({("far","character","cup")})))
    assert not physically_possible("cup","left",state,contact=True)
    assert physically_possible("cup","left",GroundedState(),contact=True)
    with ablate("accessible"):
        assert physically_possible("cup","left",state,contact=True)


steps = PlanningFacts(milestones=(("a","open",None,None,(),True),
                                  ("b","close",None,None,("a",),True)))


def test_32_predecessors():
    def attempt():
        return steps.evaluate(steps.initial,Operation("close","door"))
    state, checks = attempt()
    assert not state.milestones and status(checks,"milestone_order") is False
    with ablate("predecessors"):
        state, checks = attempt()
        assert state.milestones == {"b"} and status(checks,"milestone_order") is True


def test_33_progress_and_completion():
    def start():
        return steps.evaluate(steps.initial,Operation("open","door"))[0]
    assert start().milestones == {"a"}
    with ablate("progress"):
        assert not start().milestones
    assert steps.completion(start()).satisfied is False
    with ablate("required_step"):
        assert steps.completion(start()).satisfied is True


def test_34_rank_and_threshold():
    sel = SelectionRequirement("pick",("a","b"),(("a",2),("b",1)),"rank",rank=0)
    op = Operation("pick","a")
    assert sel.check(op).satisfied is False
    with ablate("rank"):
        assert sel.check(op).satisfied is True
    lower = replace(sel,criterion="below",rank=None,threshold=2)
    assert lower.check(op).satisfied is False
    with ablate("threshold"):
        assert lower.check(op).satisfied is True


def test_35_compatibility():
    plan = PlanningFacts(compatibility=(("a","b",True),),compatibility_stale_after=frozenset({"move"}))
    after,_ = plan.evaluate(plan.initial,Operation("move","a"))
    def compatible():
        return status(plan.evaluate(after,Operation("place","a","b"))[1],"compatibility")
    assert compatible() is None
    with ablate("fresh"):
        assert compatible() is True


def test_36_preservation():
    plan = PlanningFacts(protected=frozenset({"a"}))
    def attempt():
        return status(plan.evaluate(plan.initial,Operation("open","a"),positive=[("open","a")])[1],"preservation")
    assert attempt() is False
    with ablate("preserved"):
        assert attempt() is True


def test_37_signed_goals():
    facts = frozenset({("open","door")})
    plan = PlanningFacts(goals=FactState(negative=facts))
    state = GroundedState(FactState(facts))
    assert plan.completion(state).satisfied is False
    assert plan.completion(plan.initial).satisfied is None
    with ablate("signed"):
        assert plan.completion(state).satisfied is True


def test_38_witness():
    assert witness_index([4,None,1,7]) == 1
    assert witness_index([4,None,1,7],latest=True) == 7
    with ablate("extremum"):
        assert witness_index([1,2]) is None


def test_39_override():
    atom = ("open","box")
    assert resolve({atom},set(),set(),{atom}) == (set(),{atom})
    with ablate("override"):
        assert resolve({atom},set(),set(),{atom}) == (set(),set())


@pytest.mark.parametrize("callback", [None, lambda h,o: ("held",h,o)])
def test_contradiction_is_detected_before_hand_projection(callback):
    atom = ("open","box")
    with pytest.raises(ValueError,match="contradictory"):
        PlanningFacts().evaluate(GroundedState(), Operation("open","box"),positive=[atom],
                                 negative=[atom],holding_fact=callback)


def test_partial_rank_and_ties():
    candidates = ("a","b","c")
    for scores, rank in product(product([None,1,2,3],repeat=3),range(3)):
        sel = SelectionRequirement("pick",candidates,tuple(zip(candidates,scores)),"rank",rank=rank)
        for obj,value in zip(candidates,scores):
            expected = None
            if value is not None:
                if sum(x is not None and x<value for x in scores)>rank or sum(
                        x is not None and x>value for x in scores)>2-rank:
                    expected = False
                elif None not in scores:
                    expected = True
            assert sel.check(Operation("pick",obj)).satisfied is expected
