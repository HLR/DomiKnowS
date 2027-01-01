"""Regression cases for native planner and closed-loop control."""
from types import SimpleNamespace

import numpy as np
import torch

from domiknows.embodiedAgent.control_learning import GraspFeedback, ProgressWindow, phase_objective
from domiknows.embodiedAgent.guidance import margin_loss, training_margin
from domiknows.embodiedAgent.operations import repairs, split_operations
from domiknows.embodiedAgent.selection import checkpoint_key


def test_margin_ignores_illegal_competitors_and_reference_disagreements():
    scores = torch.tensor([[1., 2., 90.], [1., 2., 90.]], requires_grad=True)
    with training_margin(.5):
        loss = margin_loss(scores, torch.tensor([0, 0]), {0: [0, 1], 1: [1, 2]})
    loss.backward()
    assert loss.item() == 1
    assert scores.grad.tolist() == [[-.5, .5, 0.], [0., 0., 0.]]


def test_validity_bottleneck():
    assert checkpoint_key(dict(observed_success=.9), 2, valid=.99) > checkpoint_key(
        dict(observed_success=.99), 1, valid=.6)


def test_navigation_and_multiple_arguments_survive():
    tokens = "find cup put cup shelf stop".split()
    assert split_operations(tokens, {"find", "put", "stop"}, {"cup", "shelf"}) == (
        ("find", "cup"), ("put", "cup", "shelf"), ("stop",))


def test_repairs_recheck_current_world():
    facts = {("frozen", "fruit")}
    state = SimpleNamespace(holdings=(), facts=SimpleNamespace(positive=facts))
    thaw = (("unfreeze", "fruit"),)
    assert thaw in list(repairs(("slice", "fruit"), state, []))
    facts.clear()
    assert thaw not in list(repairs(("slice", "fruit"), state, []))


def test_repeated_ik_rejection_is_local_to_start_pose():
    window = ProgressWindow()
    start, pose = np.zeros(7), np.ones(7) * .1
    window.reject(start, pose, "unreachable")
    assert all(not np.allclose(p, pose) for _, p in window.retries(start, pose, True))
    assert window.skipped == 1
    start[0] += .02
    assert np.allclose(next(window.retries(start, pose, True))[1], pose)


def test_transport_then_intentional_release():
    feedback = GraspFeedback()
    actual = np.zeros(7)
    feedback.observe(True, True, 0., actual=actual)
    # A rejected command cannot consume a transport step or trigger release.
    for _ in range(10):
        assert feedback.command(actual, np.ones(7), "place")[6] == 0
    assert feedback.transport == 0
    for i in range(9):
        cmd = feedback.command(actual, np.ones(7), "place")
        assert cmd[6] == 0 and np.allclose(cmd[3:6], 0)
        actual = cmd
        feedback.observe(True, False, actual[2], actual=actual)
        assert feedback.retained == (i >= 8)
    assert feedback.command(actual, np.ones(7), "place")[6] == 1
    assert feedback.confirmed
    feedback.observe(False, False, .06, actual=actual, executed_open=True)
    assert not feedback.confirmed and not feedback.retained


def test_independent_localization_trains_only_on_closure():
    state = torch.zeros(2, 1, 7)
    target = torch.ones(2, 3, 7)
    target[0, 1:, 6] = 0
    delta = torch.zeros(2, 3, requires_grad=True)
    _, loss = phase_objective(torch.zeros_like(target), target, state, torch.ones(6), waypoint=delta)
    loss.backward()
    assert delta.grad[0].abs().sum() > 0 and delta.grad[1].abs().sum() == 0


def test_opposing_pads_required():
    from domiknows.embodiedAgent.grip import finger_contacts
    obj = SimpleNamespace(geoms=[3])
    model = SimpleNamespace(find=lambda _, name: SimpleNamespace(
        find_all=lambda _: [1 if name == "left_finger" else 2]))
    contacts = [SimpleNamespace(geom1=1, geom2=3, dist=0., frame=[1., 0., 0.])]
    physics = SimpleNamespace(bind=lambda i: SimpleNamespace(element_id=i),
                              data=SimpleNamespace(contact=contacts))
    env = SimpleNamespace(physics=physics, robot=SimpleNamespace(mjcf_model=model))
    assert not finger_contacts(env, obj)["opposed"]
    contacts.append(SimpleNamespace(geom1=2, geom2=3, dist=0., frame=[1., 0., 0.]))
    assert not finger_contacts(env, obj)["opposed"]
    contacts[-1].frame[0] = -1.
    assert finger_contacts(env, obj)["opposed"]


def test_stationary_object_or_hand_does_not_certify_lift():
    feedback = GraspFeedback()
    state = np.zeros(7)
    feedback.observe(True, True, 0., actual=state)
    for _ in range(5):
        feedback.observe(True, False, .06, actual=state)
    assert not feedback.lifted
    assert feedback.command(state, np.ones(7), "place")[6] == 0


def test_cached_ladder_produces_fresh_solver_request():
    window = ProgressWindow()
    start, pose = np.zeros(7), np.ones(7) * .02
    for _, candidate in window.retries(start, pose, True):
        window.reject(start, candidate, "failed")
    retries = list(window.retries(start, pose, True))
    assert retries and window.replans == 1
    assert all(0 < np.linalg.norm(p[:3]) <= .006 for _, p in retries)


def test_virtualhome_support_and_independent_wash_target():
    from domiknows.embodiedAgent.guidance import supports_posture
    from domiknows.embodiedAgent.quantified import bind_scopes
    assert supports_posture("sit", "couch_5", set())
    assert not supports_posture("sit", "water_glass_5", set())
    assert not supports_posture("sit", "television_6", set())
    group = ((True, "grab", ("x0",)), (True, "wash", ("x1",)))
    bound = next(bind_scopes(group, ["dish_soap_1", "plate_2"], {("grabbable", "dish_soap_1")}))
    assert bound == ((True, "grab", ("dish_soap_1",)), (True, "wash", ("plate_2",)))


def test_saved_event_survives_trace_rollover():
    window = ProgressWindow()
    pose = np.zeros(7)
    window.measured(pose, pose, True, 3, 0.)
    window.mark("acquired", 3)
    for _ in range(80):
        window.measured(pose, pose, False, 0, 0.)
    assert window.events[0]["before"][0]["contact"]
    assert len(window.events[0]["after"]) == 10


def test_standalone_supervised_restores_best_validation_epoch(monkeypatch, tmp_path):
    import test_regr.EmbodiedAgentInterface.main as main

    model = torch.nn.Linear(1, 1)
    model.loss = None
    program = SimpleNamespace(model=model)
    args = SimpleNamespace(program="solver", model=str(tmp_path / "best.pt"), epochs=3,
                           eval_every_epoch=False, lr=.01, max_steps=10, use_dfa=True)
    optimizers, saved = [], []
    monkeypatch.setattr(main, "build_trainable_program", lambda *a: (program, None))
    monkeypatch.setattr(main, "_maybe_train_vlabench_auxiliary", lambda *a: None)
    monkeypatch.setattr(main, "print_score", lambda *a: None)

    def update(stage, domain, program, *a, **kwargs):
        optimizers.append(kwargs["Optim"](model.parameters()))
        with torch.no_grad():
            model.weight.fill_(program.global_epoch)

    monkeypatch.setattr(main.agents, "train_program_stage", update)
    monkeypatch.setattr(main, "sequence_score", lambda *a, **kw: dict(
        observed_success=1., exact_sequence=[.3, .7, .4][program.global_epoch - 1]))
    monkeypatch.setattr(main, "save_eai_checkpoint",
                        lambda *a, **kw: saved.append((kw["epoch"], model.weight.item())))
    main.train_program(args, [1], [2], [], "cpu")
    assert saved == [(2, 2.)]
    assert len(set(map(id, optimizers))) == 1


def test_decision_counts_exclude_finite_mask(monkeypatch):
    from domiknows.embodiedAgent import guidance
    events = []

    class Guide:
        domain = "eai"
        name = staticmethod(str)

        def __call__(self, state):
            return None, "test"

    monkeypatch.setattr(guidance, "_notify", lambda _, **kw: events.append(kw))
    guidance.ranked_logits(SimpleNamespace(decision_guide=Guide()), 0,
                           torch.tensor([1., -1e9, -torch.inf]), 0,
                           raw=torch.tensor([1., 4., 2.]))
    assert events[0]["legal"] == 1
    assert events[0]["unmasked_model"] == "1" and events[0]["model"] == "0"
