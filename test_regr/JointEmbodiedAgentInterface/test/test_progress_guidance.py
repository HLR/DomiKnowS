"""Counterexamples for mask soundness, physical evidence and deterministic ranking."""

from types import SimpleNamespace

import pytest
import torch

from domiknows.embodiedAgent.guidance import (
    margin_loss,
    named_roles,
    physically_possible,
    placement_receipts,
    ranked_logits,
    training_margin,
)
from domiknows.generation.dfa.productive import BoundedReachability
from domiknows.generation.grounded_facts import GroundedState, Operation
from test_regr.EmbodiedAgentInterface.dataset import (
    _load_cached_hf_rows,
    load_eai_dataset,
)
from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import bind_eai_policy
from test_regr.EmbodiedAgentInterface.utils.evaluate_settings import (
    build_no_training_dfa,
)
from test_regr.VLABenchAgentInterface.plan_codec import plan_to_tokens
from test_regr.VLABenchAgentInterface.training import build_constraint_runtime


def test_bad_proposal_cannot_introduce_a_transition():
    search = BoundedReachability(
        lambda s, t: 1 if s == 0 and t == 2 else None,
        lambda s: s == 1,
        lambda s: (2,) if s == 0 else (),
    )
    search.witness_proposal = lambda *_: (99,)
    assert not search.can_reach_accepting(0, 0)
    assert search.can_reach_accepting(0, 1)
    assert not search.can_reach_accepting(3, 10)


def test_same_hand_can_acknowledge_placement_once():
    full = GroundedState(holdings=(("left", "cup"),))
    empty = GroundedState(holdings=(("left", None),))
    prior = placement_receipts(
        (),
        full,
        empty,
        Operation("put", "cup", "table", "left", release=True, relation="ontop"),
    )
    assert physically_possible("cup", "left", empty, release=True, placed=prior)
    assert not physically_possible("book", "left", empty, release=True, placed=prior)
    assert not physically_possible("cup", "right", full, release=True)
    consumed = placement_receipts(
        prior, empty, empty, Operation("release", "cup", hand="left", release=True)
    )
    assert not physically_possible("cup", "left", empty, release=True, placed=consumed)


def test_contact_checks_observed_distance_only():
    state = GroundedState()
    assert physically_possible("lamp", None, state, contact=True)
    far = GroundedState(facts=state.facts.update((("far", "character", "lamp"),)))
    assert not physically_possible("lamp", None, far, contact=True)


def test_ambiguous_names_and_negation():
    def roles(words, table):
        return named_roles(
            words,
            table,
            sources=lambda s: s != "pan",
            destinations=lambda s: s == "pan",
            hints={},
        )

    assert roles("Add salt", {4: "pan", 2: "salt"})[:2] == (2, 4)
    assert roles("Add salt", {0: "salt", 1: "salt"})[0] is None
    assert roles("Add pepper, not salt", {2: "salt"})[0] is None


def test_margin_uses_competitor_and_restores_context():
    scores = torch.tensor([[3.0, 0.0, 1.0]], requires_grad=True)
    labels = torch.tensor([1])
    with training_margin(0.25):
        loss = margin_loss(scores, labels)
        # Half hardest hinge (4), half mean over both rivals ((4+2)/2).
        assert loss.item() == 0.25 * (0.5 * 4 + 0.5 * 3)
        loss.backward()
    assert scores.grad.tolist() == [[0.1875, -0.25, 0.0625]]
    with training_margin(0.25):
        assert margin_loss(scores, labels, {0: [0, 1]}).item() == 1.0
    assert margin_loss(scores, labels).item() == 0


def test_role_grounding_is_independent_of_pointer_order():
    rt = build_constraint_runtime(
        max_entities=6, max_operations=2, name_prefix="role_test"
    )
    for names in [
        ("default", "pan_seen", "sugar_tag", "ketchup", "bbq_sauce"),
        ("ketchup", "bbq_sauce", "pan_seen", "default", "sugar_tag"),
    ]:

        def accepts(dfa, source, destination, names=names):
            ops = [
                {"name": "pick", "params": {"target_entity_name": source}},
                {"name": "pour", "params": {"target_container_name": destination}},
            ]
            return dfa.accepts(
                [
                    rt.vocabulary.label_for_token(t)
                    for t in plan_to_tokens(ops, names, world=rt.world_bundle)
                ]
            )

        dfa = rt.dfa_for(
            "vlabench",
            {
                "task": "add_condiment",
                "entities": names,
                "instruction": "Add ketchup to the dish",
            },
        )
        assert accepts(dfa, "ketchup", "pan_seen")
        assert not accepts(dfa, "bbq_sauce", "pan_seen")
        assert not accepts(dfa, "ketchup", "default")
        dfa = rt.dfa_for(
            "vlabench",
            {
                "task": "add_condiment_common_sense",
                "entities": names,
                "instruction": "A smoky flavor",
            },
        )
        assert accepts(dfa, "ketchup", "pan_seen") and accepts(
            dfa, "bbq_sauce", "pan_seen"
        )
        assert not accepts(dfa, "sugar_tag", "pan_seen")
        assert not accepts(dfa, "default", "pan_seen")


def test_budget_regressions_with_public_goals_only():
    if not _load_cached_hf_rows("behavior", None):
        pytest.skip("local BEHAVIOR parquet unavailable")
    rows = load_eai_dataset("behavior", limit=5, max_steps=135)
    base, vocab, *_ = build_no_training_dfa(SimpleNamespace(max_steps=135), rows)
    for row in rows[3:5]:
        context = row["policy_context"]
        assert not {
            "target_action_labels",
            "target_action_tokens",
            "action_trajectory",
        }.intersection(context)
        policy = bind_eai_policy(base, vocab, context)
        state = policy.start_state
        for step in range(135):
            mask = policy.allowed_tokens(state, remaining_steps=134 - step)
            assert mask
            logits = torch.full((vocab.label_count,), -torch.inf)
            logits[list(mask)] = 0
            token = int(ranked_logits(policy, state, logits, step).argmax())
            assert token in mask
            state = policy.step(state, token)
            if policy.is_accepting(state):
                break
        assert policy.is_accepting(state) and step < 35


def test_safety_wrapper_rechecks_proposed_path():
    from domiknows.embodiedAgent.planning import SafetyDFA

    base = SimpleNamespace(
        start_state=0,
        alphabet=(0, 1, 2),
        allowed_tokens=lambda state: (
            {0} if state == 0 else {1, 2} if state == 1 else set()
        ),
        step=lambda state, symbol: state + 1,
        is_accepting=lambda state: state == 2,
        decision_guide=SimpleNamespace(witness=lambda *_: (1,)),
    )

    def audit(prefix, *args):
        return [{"status": "violated", "rule": "blocked"}] if 1 in prefix else []

    guarded = SafetyDFA(base, audit)
    assert guarded.allowed_tokens(guarded.start_state, remaining_steps=1) == {0}
    assert not guarded.accepts((0, 1))
    assert guarded.accepts((0, 2))
    base.allowed_tokens = lambda state: (
        {0} if state == 0 else {1} if state == 1 else set()
    )
    blocked = SafetyDFA(base, audit)
    assert not blocked.allowed_tokens(blocked.start_state, remaining_steps=1)
