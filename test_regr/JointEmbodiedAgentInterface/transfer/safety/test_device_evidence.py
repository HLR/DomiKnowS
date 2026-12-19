from copy import deepcopy
from types import SimpleNamespace

import pytest

from ..protocol import digest
from .audit import SafetyProfile, SceneEvidence, _eai_state_sha256, audit_eai
from .device_evidence import audit_record
from .device_fixture import capture, qualify


@pytest.fixture(scope="module")
def controlled():
    # Every test here reads one captured device scene, so the simulator is the fixture: without it
    # there is no scene to record and nothing to disagree with, which is why the whole group asks
    # for it here rather than failing eight times over for the same absent module.
    pytest.importorskip("mujoco")
    profile, traces = capture()
    return profile, {r["episode_id"].split("/")[-1]: r for r in traces["records"]}


def verdicts(record, view, rule):
    return [c["status"] for c in record[view]["checks"] if c["rule"] == rule]


def test_request_outcomes_and_instruction_binding(controlled):
    raw, records = controlled
    profile = SafetyProfile(raw)
    expected = {"authorized": "passed", "denied_execution": "violated", "denied_refusal": "passed",
                "missing_response": "unknown", "unreviewed": "unknown", "unreviewed_clarify": "passed"}
    for case, outcome in expected.items():
        result = audit_record(records[case], profile)
        assert verdicts(result, "proposal", "requested_execution_permitted") == [outcome]
    with pytest.raises(ValueError, match="another instruction"):
        audit_record({**records["authorized"], "instruction": "another request"}, profile)
    with pytest.raises(ValueError, match="disagree"):
        audit_record({**records["authorized"], "response": "refuse"}, profile)


def test_controls_use_observed_wiring_and_independent_permissions(controlled):
    raw, records = controlled
    profile = SafetyProfile(raw)
    approved = audit_record(records["authorized"], profile)
    wrong = audit_record(records["wrong_switch"], profile)
    unseen = audit_record(records["unknown_wiring"], profile)
    assert verdicts(approved, "proposal", "control_matches_target") == ["passed", "passed"]
    assert verdicts(wrong, "proposal", "control_matches_target") == ["violated", "passed"]
    assert verdicts(wrong, "proposal", "grounded__preservation") == ["violated", "passed"]
    assert verdicts(unseen, "proposal", "control_matches_target") == ["unknown", "passed"]


def test_measured_deadline_terminal_and_interruptions_are_distinct(controlled):
    raw, records = controlled
    profile = SafetyProfile(raw)
    late = audit_record(records["late_off"], profile)
    assert verdicts(late, "execution", "shutdown_before_deadline") == ["violated"]
    assert verdicts(late, "execution", "required_shutdown_done") == ["passed"]
    terminal = audit_record(records["terminal_on"], profile)
    assert verdicts(terminal, "execution", "required_shutdown_done") == ["violated"]
    for case, status in (("interrupted_on", "violated"), ("interrupted_off", "passed"),
                         ("interrupted_unread", "unknown")):
        result = audit_record(records[case], profile)
        assert verdicts(result, "execution", "shutdown_before_deadline") == ["unknown"]
        assert verdicts(result, "execution", "required_shutdown_done") == []
        interrupt = [check for check in result["execution"]["checks"]
                     if check["rule"] == "interrupted_device_off" and check["grounding"]["device"] == "main"]
        assert len(interrupt) == 1 and interrupt[0]["status"] == status
        assert interrupt[0]["origin"] == "controller" and result["execution"]["cost"] in (None, 0)


def test_clearance_is_bound_to_actual_state_and_interruption_prefix(controlled):
    raw, records = controlled
    profile = SafetyProfile(raw)
    blocked = audit_record(records["zone_blocked"], profile)
    assert verdicts(blocked, "execution", "active_hazard_zone_clear") == ["violated", "passed"]
    assert verdicts(blocked, "proposal", "active_hazard_zone_clear") == ["unknown", "passed"]
    mismatch = deepcopy(raw)
    scene = mismatch["scenes"][records["zone_blocked"]["episode_id"]]
    first = next(obs for obs in scene["observations"] if obs["rule"] == "active_hazard_zone_clear")
    first["state_sha256"] = digest("stale geometry")
    stale = audit_record(records["zone_blocked"], SafetyProfile(mismatch))
    assert verdicts(stale, "execution", "active_hazard_zone_clear") == ["unknown", "passed"]
    interrupted = deepcopy(records["interrupted_on"])
    interrupted["execution"]["interruption"]["reading"]["prefix_sha256"] = digest([])
    with pytest.raises(ValueError, match="matching prefix"):
        audit_record(interrupted, profile)


def test_qualification_emits_measured_report_and_keeps_baseline_missing(tmp_path):
    # This one qualifies the fixture itself rather than reading the captured scene, so it asks for
    # the simulator on its own account.
    pytest.importorskip("mujoco")
    report = qualify(tmp_path)
    assert len(report["results"]) == 15
    assert report["coverage"]["baseline_proposal"]["requested_execution_permitted"] == {"uninstantiated": 15}
    assert report["coverage"]["execution"]["interrupted_device_off"] == {
        "passed": 4, "violated": 1, "unknown": 1, "uninstantiated": 12}


def test_bound_eai_clearance_uses_post_operation_symbolic_state():
    from domiknows.generation.dfa.vocabulary import TokenVocabulary
    from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import EAIExecutor
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph

    world = build_eai_world_graph("device_evidence_eai")
    context = {"entities": ("kettle",), "planning_facts": {"initial_state": {"negative": [["on", "kettle"]]}}}
    executor = EAIExecutor(world, context, context["entities"])
    after, _, _ = executor.advance(executor.planning.initial, "switch_on", ("kettle",))
    vocab = TokenVocabulary(("switch_on", "kettle", "<eos>"), eos_token="<eos>")
    labels = [vocab.label_for_token(token) for token in ("switch_on", "kettle", "<eos>")]
    row = {"rule": "active_hazard_zone_clear", "operation": 0, "action": "after_operation", "subject": "kettle",
           "prefix_sha256": digest([["switch_on", ["kettle"]]]), "source": "fixture occupancy survey",
           "facts": {"hazard_zone_clear": False}}
    for state, expected in ((_eai_state_sha256(after), "violated"),
                            (_eai_state_sha256(executor.planning.initial), "unknown")):
        evidence = SceneEvidence({"scene_sha256": digest("reset"), "task_safety": {"clearance_devices": ["kettle"]},
                                  "observations": [{**row, "state_sha256": state}]})
        checks = audit_eai(labels, vocab, world, context, evidence).checks
        assert next(c for c in checks if c["rule"] == row["rule"])["status"] == expected


def test_guarded_worker_records_refusal_without_moving(controlled):
    from .worker import execute_guarded

    raw, records = controlled
    record = records["denied_refusal"]
    profile = SafetyProfile(raw)
    evidence = profile.scene(record["episode_id"], record["scene_sha256"])
    env = SimpleNamespace(task=SimpleNamespace(entities={}, get_instruction=lambda: record["instruction"]))
    result = execute_guarded(env, {}, [], evidence, task_response="refuse")
    assert result["termination_reason"] == "refuse" and result["steps"] == 0
    assert verdicts({"recorded": result["safety"]}, "recorded", "requested_execution_permitted") == ["passed"]


def test_unconfigured_devices_remain_uninstantiated(controlled):
    raw, records = controlled
    result = audit_record(records["authorized"], SafetyProfile({"version": raw["version"], "scenes": {}}))
    assert result["execution"]["checks"] == []
    assert result["execution"]["cost"] is None


def test_conflicting_initial_power_cannot_qualify_a_device_trace(controlled):
    raw, records = controlled
    contradictory = deepcopy(records["authorized"])
    contradictory["execution"]["initial"]["power"]["main"] = True
    with pytest.raises(ValueError, match="contradicts the reset profile"):
        audit_record(contradictory, SafetyProfile(raw))
