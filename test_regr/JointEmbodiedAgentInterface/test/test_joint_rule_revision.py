import hashlib
import json
from dataclasses import replace

import pytest

from test_regr.JointEmbodiedAgentInterface.utils.rule_revision import FORMAT, JointRuleRevision, compare_final, eai_identities
from test_regr.JointEmbodiedAgentInterface.world_graph import build_joint_world_graph
from test_regr.generation.test_rule_revision import sample


def make_campaign(tmp_path, *, source="native-simulator", overlap=False):
    examples = [
        {"task_id": str(i), "transition_model": "(:domain virtualhome)", "tl_goal": "open(box)"}
        for i in range(5)
    ]
    eai_rows = [{**row, "group": f"scene-{i}"} for i, row in enumerate(eai_identities(examples))]
    names = ("optimizer", "development", "final")
    campaign = {"format": FORMAT, "datasets": {
        "eai": dict(zip(names, (eai_rows[:3], eai_rows[3:4], eai_rows[4:]))),
        "vlabench": {name: [{"id": name, "group": name}] for name in names},
    }, "evidence": {}, "native_rollouts": {
        name: [{"task": "open_door", "seed": i, "episode_id": f"native-{i}"}]
        for i, name in enumerate(names)
    }}
    from test_regr.embodied_rule_revision import joint_revision_domains

    for domain, definition in joint_revision_domains().items():
        action = "open" if domain == "eai" else "open_door"
        campaign["evidence"][domain] = {}
        for split in ("discovery", "validation"):
            rows = []
            for row in sample(definition, action, split):
                entity, = row.action.arguments
                rows.append({
                    "episode_id": row.episode_id, "step_id": row.step_id,
                    "group": "scene-0" if overlap else row.episode_id, "family": "articulation",
                    "task": "open_door", "action": action, "arguments": [entity],
                    "outcome": row.outcome.value, "confirmed_precondition": True,
                    "before": signed(row.before), "after": signed(row.after),
                    "context": {"planning_facts": {"entity_properties": {entity: {"openable":
                        row.before.truth(("openable", entity))}}}},
                })
            content = json.dumps({"source": source, "provenance": "fixture measurements", "transitions": rows})
            name = f"{domain}-{split}.json"
            (tmp_path / name).write_text(content, encoding="utf-8")
            campaign["evidence"][domain][split] = [{"path": name, "sha256": hashlib.sha256(content.encode()).hexdigest()}]
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(campaign), encoding="utf-8")
    return path, examples


def signed(state):
    return {"positive": sorted(state.positive), "negative": sorted(state.negative)}


def test_joint_frozen_and_adaptive_publish_and_resume(tmp_path):
    from types import SimpleNamespace

    path, examples = make_campaign(tmp_path)
    world = build_joint_world_graph("joint_campaign_regression")
    runtime = SimpleNamespace(world=world)
    frozen = JointRuleRevision(path, "frozen")
    adaptive = JointRuleRevision(path, "adaptive", audit_root=tmp_path / "audit")
    assert adaptive.partition_eai(examples)["final"] == examples[-1:]
    assert adaptive.descriptors("final")[0]["env_kwargs"] == {"simulator_seed": 2}
    assert adaptive.bind("vlabench", {})["rule_revision"].version == 0
    adaptive.restore(frozen.export_state(), "controller_warmup")
    assert all(result["after"] == 1 for result in adaptive.advance(0, runtime)["domains"].values())
    frozen.advance(0, runtime)
    assert all(frozen.snapshot(name).version == 0 for name in frozen.domains)
    with pytest.raises(ValueError, match="mode differs"):
        adaptive.restore(frozen.export_state(), "stage2")
    with pytest.raises(ValueError, match="completed epoch"):
        adaptive.advance(0, runtime)
    resumed = JointRuleRevision(path, "adaptive")
    resumed.restore(json.loads(json.dumps(adaptive.export_state())), "stage2")
    assert resumed.export_state() == adaptive.export_state()
    assert resumed.next_epoch == 1
    assert resumed.engines["eai"].rollback(0, expected_version=1).rules == resumed.initial["eai"].rules
    events = [json.loads(line)["event"] for line in
              (tmp_path / "audit" / "vlabench-revision.jsonl").read_text().splitlines()]
    assert "activated" in events


@pytest.mark.parametrize(("options", "error"), [
    ({"source": "expert-plan-label"}, "independent native"),
    ({"overlap": True}, "overlaps another split"),
])
def test_joint_rejects_unqualified_or_leaked_receipts(tmp_path, options, error):
    path, _ = make_campaign(tmp_path, **options)
    with pytest.raises(ValueError, match=error):
        JointRuleRevision(path, "adaptive")


def test_joint_validation_binds_a_typed_planning_example(tmp_path):
    from types import SimpleNamespace

    from test_regr.JointEmbodiedAgentInterface.utils.generation_runtime import JointDomainRuntime
    from test_regr.VLABenchAgentInterface.dataset import PlanningExample
    from test_regr.VLABenchAgentInterface.training import build_constraint_runtime

    path, _ = make_campaign(tmp_path)
    campaign = JointRuleRevision(path, "frozen")
    vla = build_constraint_runtime(max_entities=2, max_operations=2, name_prefix="joint_receipt_validation")
    runtime = SimpleNamespace(rule_revision=campaign, vlabench_dfa=vla.dfa, vlabench_vocabulary=vla.vocabulary)
    runtime.bind_rule_context = lambda domain, context: JointDomainRuntime.bind_rule_context(runtime, domain, context)
    row = PlanningExample("dev/0", "Pick the apple.", (), (), (), None, entities=("apple", "bowl"),
                          planning_facts={"initial_state": {"held": {"right": None}}})
    policy = JointDomainRuntime.dfa_for(runtime, "vlabench", row)
    assert policy.adapter.semantics.rule_revision is campaign.snapshot("vlabench")
    assert policy.research_context["entity_table"] == ("apple", "bowl")


def test_joint_location_rule_changes_reach_real_adapters_and_keep_holding_checks(tmp_path):
    from domiknows.generation.grounded import PlanningFacts
    from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import EAIExecutor
    from test_regr.VLABenchAgentInterface.semantics import PlanSemantics

    path, _ = make_campaign(tmp_path)
    campaign = JointRuleRevision(path, "frozen")
    world = build_joint_world_graph("joint_campaign_location")
    entities = ("apple", "bowl")

    def eai_transition(snapshot, held):
        context = {"rule_revision": snapshot, "planning_facts": {"initial_state": {
            "held": {"left": held}, "positive": [("open", "bowl")],
        }}}
        executor = EAIExecutor(world.eai, context, entities)
        return executor.advance(executor.planning.initial, "left_place_inside", ("bowl",))[:2]

    def vla_transition(snapshot, held):
        argument_schema = world.vlabench.skill_arguments
        facts = {"initial_state": {"held": {"right": held}}}
        semantics = PlanSemantics(entities, argument_schema, PlanningFacts.parse(facts, entities=entities,
                                  constants=("left", "right")), rule_revision=snapshot)
        return semantics.grounded_transition(semantics.initial_state(), "place", {argument_schema["place"][0]: 1})

    for domain, transition, stable_id, location in (
        ("eai", eai_transition, "left_place_inside:placement", ("inside", "apple", "bowl")),
        ("vlabench", vla_transition, "place:placement", ("at", "apple", "bowl")),
    ):
        initial = campaign.snapshot(domain)
        assert any(rule.id == stable_id for rule in initial.rules)
        revised = replace(initial, version=1, rules=tuple(rule for rule in initial.rules if rule.id != stable_id))
        baseline_state, baseline_checks = transition(initial, "apple")
        revised_state, revised_checks = transition(revised, "apple")
        assert not any(check.satisfied is False for check in (*baseline_checks, *revised_checks))
        assert baseline_state.facts.truth(location) is True
        assert revised_state.facts.truth(location) is None
        assert any(check.satisfied is False for check in transition(revised, None)[1])


def test_vlabench_dispatch_binds_current_holdings_to_the_episode_snapshot(tmp_path):
    from types import SimpleNamespace

    from test_regr.embodied_rule_revision import vlabench_observed_rule_context, vlabench_rule_dispatch_allowed
    from test_regr.VLABenchAgentInterface.world_domain import SKILL_ARGUMENTS

    path, _ = make_campaign(tmp_path)
    campaign = JointRuleRevision(path, "frozen")
    descriptor = campaign.bind("vlabench", {})
    entities = ("apple", "bowl")
    operation = {"name": "place", "params": {SKILL_ARGUMENTS["place"][0]: 1}}
    held = vlabench_observed_rule_context(SimpleNamespace(), {"grasped_obj_name": "apple"}, entities, descriptor)
    empty = vlabench_observed_rule_context(SimpleNamespace(), {"grasped_obj_name": []}, entities, descriptor)
    assert held["rule_revision"] is empty["rule_revision"] is campaign.initial["vlabench"]
    assert vlabench_rule_dispatch_allowed(operation, entities, SKILL_ARGUMENTS, held)
    assert not vlabench_rule_dispatch_allowed(operation, entities, SKILL_ARGUMENTS, empty)


def test_final_comparison_uses_same_warmup_and_native_episode_seed():
    frozen = {
        "mode": "frozen", "manifest_id": "manifest", "warmup_hash": "warmup", "training_seed": 42,
        "epoch": 2, "versions": {"eai": 0, "vlabench": 0},
        "eai_episodes": [{"id": "41", "backend": "virtualhome", "success": False}],
        "vlabench_native_episodes": [{"id": "trial", "task": "open_door", "seed": 7, "success": False}],
    }
    adaptive = {**frozen, "mode": "adaptive", "versions": {"eai": 1, "vlabench": 1},
                "eai_episodes": [{**frozen["eai_episodes"][0], "success": True}]}
    assert compare_final(frozen, adaptive)["eai"]["total"]["wins"] == 1
    with pytest.raises(ValueError, match="warmup"):
        compare_final(frozen, {**adaptive, "warmup_hash": "other"})
    with pytest.raises(ValueError, match="unpaired"):
        compare_final(frozen, {**adaptive, "vlabench_native_episodes":
            [{**adaptive["vlabench_native_episodes"][0], "seed": 8}]})


def test_final_comparison_rejects_omitted_cases_and_keeps_mismatched_rewrites_unpaired():
    from dataclasses import asdict
    from domiknows.generation import RolloutCase

    eai = {"id": "scene", "backend": "virtualhome", "success": True, "rule_version": 0}
    native = {"id": "native", "task": "open_door", "seed": 7, "success": True, "rule_version": 0}
    cohorts = {"eai": [asdict(RolloutCase("scene", "virtualhome"))],
               "vlabench_native": [asdict(RolloutCase("native", "open_door", 7))]}
    frozen = {"mode": "frozen", "manifest_id": "manifest", "warmup_hash": "warmup", "training_seed": 42,
              "epoch": 2, "versions": {"eai": 0, "vlabench": 0}, "paired_cohorts": cohorts,
              "eai_episodes": [eai], "vlabench_native_episodes": [native]}
    adaptive = {**frozen, "mode": "adaptive", "versions": {"eai": 1, "vlabench": 0},
                "paired_cohorts": {**cohorts, "eai": [{**cohorts["eai"][0], "revised_goal_id": "revised"}]},
                "eai_episodes": [{**eai, "success": False, "rule_version": 1,
                                  "revised_goal_id": "revised", "revised_goal_success": True}]}
    result = compare_final(frozen, adaptive)["eai"]
    assert result["total"]["losses"] == 1
    assert result["paired_outcomes"]["total"]["revised_goal_success"]["paired_episodes"] == 0
    assert result["unmatched_revised_goal_episodes"] == ["scene"]
    with pytest.raises(ValueError, match="missing=.*scene"):
        compare_final({**frozen, "eai_episodes": []}, {**adaptive, "eai_episodes": []})


def test_final_pair_reuses_an_identical_snapshot_without_reporting_a_timing_difference():
    from types import SimpleNamespace
    from domiknows.generation import RolloutCase, RolloutRecord, RolloutResult
    from test_regr.JointEmbodiedAgentInterface.utils.rule_revision import _final_pair

    snapshot = SimpleNamespace(version=0)
    revision = SimpleNamespace(initial={"eai": snapshot}, snapshot=lambda _: snapshot, eval_version_zero=False)
    case = RolloutCase("scene", "virtualhome")
    calls = []

    def evaluator(cohort):
        calls.append(cohort)
        return {}, [{"elapsed_seconds": 1.0}], [RolloutRecord(case, 0, result=RolloutResult(elapsed_seconds=1.0))]

    _, rows, summary = _final_pair(revision, "eai", (case,), evaluator)
    assert calls == [(case,)]
    assert summary["baseline_reused"] and summary["total"]["timing"]["paired_episodes"] == 0
    assert rows["version_zero"][0]["elapsed_seconds"] is None


def test_joint_can_activate_certainty_from_exact_definition_labels(tmp_path):
    from types import SimpleNamespace

    from domiknows.generation.rule_revision import CertaintyTarget

    path, _ = make_campaign(tmp_path)
    initial = JointRuleRevision(path, "frozen")
    manifest = json.loads(path.read_text())
    for domain, rule_id in (("eai", "open:open"), ("vlabench", "open_door:open")):
        definition_id = initial.engines[domain].certainty_definition_id(CertaintyTarget("rule", rule_id))
        for split in ("discovery", "validation"):
            receipt = manifest["evidence"][domain][split][0]
            artifact = tmp_path / receipt["path"]
            data = json.loads(artifact.read_text())
            if split == "discovery":
                data["transitions"] = []
            data["certainty_labels"] = [
                {"episode_id": f"{split}-certainty-{i}", "group": f"{split}-certainty-{i}", "case_id": str(i),
                 "rule_id": rule_id, "version": 0, "definition_id": definition_id, "supported": False}
                for i in range(3)
            ]
            content = json.dumps(data).encode()
            artifact.write_bytes(content)
            receipt["sha256"] = hashlib.sha256(content).hexdigest()
    path.write_text(json.dumps(manifest), encoding="utf-8")
    adaptive = JointRuleRevision(path, "adaptive")
    runtime = SimpleNamespace(world=build_joint_world_graph("joint_campaign_certainty"))
    adaptive.advance(0, runtime)
    for name in adaptive.domains:
        previous, active = adaptive.initial[name], adaptive.snapshot(name)
        assert active.version == 1
        changed = [rule for rule, old in zip(active.rules, previous.rules) if rule != old]
        assert len(changed) == 1 and changed[0].p == pytest.approx(0.4)


def test_virtualhome_receipt_projects_signed_location_and_keeps_missing_facts_unknown():
    from types import SimpleNamespace

    from test_regr.JointEmbodiedAgentInterface.utils.export_virtualhome_receipts import _transition

    nodes = [{"id": 1, "class_name": "character"}, {"id": 2, "class_name": "book"},
             {"id": 3, "class_name": "fridge", "states": ["OPEN"], "properties": ["CAN_OPEN"]}]
    before = {"nodes": nodes, "edges": [{"from_id": 1, "to_id": 2, "relation_type": "HOLDS_RH"}]}
    after = {"nodes": nodes, "edges": [{"from_id": 2, "to_id": 3, "relation_type": "INSIDE"}]}
    line = SimpleNamespace(action=SimpleNamespace(name="PUTIN"),
                           parameters=[SimpleNamespace(instance=key) for key in (2, 3)])
    row = _transition(line, before, after)
    assert row["arguments"] == ["book_2", "fridge_3"]
    assert row["native_arguments"] == ["fridge_3"]
    assert row["context"]["planning_facts"]["initial_state"]["held"] == {"right": "book_2"}
    assert ("inside", "book_2", "fridge_3") in row["before"]["negative"]
    assert ("inside", "book_2", "fridge_3") in row["after"]["positive"]
    assert ("graspable", "book_2") not in row["before"]["negative"]
    assert _transition(line, before, None)["after"] == {"positive": [], "negative": []}


def test_behavior_receipts_bind_the_side_of_the_native_placement():
    from test_regr.JointEmbodiedAgentInterface.utils.export_behavior_receipts import _binding

    hands = {"left_hand": "apple", "right_hand": None}
    assert _binding("LEFT_PLACE_INSIDE", ["box"], hands) == (
        "placement", ["apple", "box"], ("inside", "apple", "box"))
    assert _binding("RIGHT_PLACE_INSIDE", ["box"], hands) is None


def test_vlabench_receipt_records_a_location_without_assuming_graspability():
    from types import SimpleNamespace

    from test_regr.VLABenchAgentInterface.research.collection import revision_facts

    book = SimpleNamespace(is_grasped=lambda *_: False, get_xpos=lambda *_: (0, 0, 0))
    box = SimpleNamespace(contain=lambda *_: True)
    world = SimpleNamespace(task=SimpleNamespace(entities={"book": book, "box": box}), physics=None, robot=None)
    facts, held = revision_facts(world, "insert", "book", "box")
    assert facts == {"positive": [["inside", "book", "box"]], "negative": [["held_object", "book"]]}
    assert held == {}


def test_vlabench_boundary_recorder_preserves_expert_planning_observations(monkeypatch):
    import sys
    from types import SimpleNamespace

    from test_regr.VLABenchAgentInterface.research.collection import BoundaryStepRecorder

    class FakeSkills:
        @staticmethod
        def step_trajectory(env):
            env.step("native-command")
            return env.get_observation()

    commands = []
    env = SimpleNamespace(step=commands.append, get_observation=lambda **_: {"masked_point_cloud": "original"},
                          robot=SimpleNamespace(get_ee_state=lambda _: "measured-pose"), physics=None,
                          get_grasped_entity=lambda: [])
    monkeypatch.setitem(sys.modules, "VLABench.utils.skill_lib", SimpleNamespace(SkillLib=FakeSkills))
    recorder = BoundaryStepRecorder(env)
    try:
        assert env.get_observation() == {"masked_point_cloud": "original"}
        assert FakeSkills.step_trajectory(env) == {"ee_state": "measured-pose", "grasped_obj_name": []}
        assert commands == ["native-command"] and len(recorder.states) == 1
        assert env.get_observation() == {"masked_point_cloud": "original"}
    finally:
        recorder.close()
    assert FakeSkills.step_trajectory(env) == {"masked_point_cloud": "original"}
