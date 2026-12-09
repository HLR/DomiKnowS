"""Counterexamples for expanded DomiKnowS, pointer and scoring contracts."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_regr.VLABenchAgentInterface.plan_codec import PlanVocabulary

from ..executor_policy import bind_plan_policy
from .campaign import check_splits, official_states, paired, report_markdown
from .compatibility import placement_witness
from .executor import ExpansionExecutor, candidate_slots, rotate, tool_frame
from .infer import observation_context
from .protocol import (DESTINATION, EXECUTOR, SUBJECT, constraint_observation, executor_profile,
                       expansion_vocabulary, operation, operations, predicate_progress, public_observation,
                       suite_rows)
from .scoring import calibration_plan, native_score, problem
from .safety import audit_native_interruption, audit_safety


@pytest.fixture(scope='module')
def setup():
    original = PlanVocabulary.default(max_entities=8)
    catalog = [{'kind': kind} for kind in ('object', 'object', 'drawer', 'drawer', 'zone', 'control')]
    context = {'entity_table': [str(i) for i in range(len(catalog))],
               **constraint_observation(catalog, {2: False, 3: True})}
    return original, expansion_vocabulary(original), context


def labels(vocab, *plan):
    tokens = []
    for op in plan:
        tokens.append('skill:' + op['name'])
        for key, value in op['params'].items():
            tokens.extend(('arg:' + key, f'obj:{value}'))
    return [vocab.label_for_token(token) for token in (*tokens, vocab.eos_token)]


def test_directed_push_reuses_label_rows(setup):
    original, vocab, context = setup
    plan = operation('push', subject=0, destination=4)
    assert original.tokens == vocab.tokens
    assert original.skill_argument_map['push'] == ()
    assert vocab.skill_argument_map['push'] == (SUBJECT, DESTINATION)
    assert operations(vocab, labels(vocab, plan), 6) == [plan]
    dfa = bind_plan_policy(EXECUTOR, vocab, 8, context, executor_profile())
    assert dfa.accepts(labels(vocab, plan))
    assert not dfa.accepts(labels(vocab, operation('push', destination=4)))
    assert not dfa.accepts(labels(vocab, operation('push', 0, 3)))


def test_shutoff_uses_an_explicit_checkpoint_label_and_preserves_legacy_prompt(setup):
    saved, old, context = setup
    extended = replace(saved, skills=(*saved.skills, 'turn_off'),
                       skill_arguments=(*saved.skill_arguments, ('turn_off', (SUBJECT,))))
    vocab = expansion_vocabulary(extended)
    assert extended.tokens == vocab.tokens
    public = {'instruction': 'Turn off the selected control', 'images': [], 'entities': context['entity_table']}
    assert observation_context(public) == observation_context(public, old)
    assert '"turn_off"' in observation_context(public, vocab)['_matched_core']
    plan = [operation('turn_off', 5)]
    assert operations(vocab, labels(vocab, *plan), 6) == plan
    policy = bind_plan_policy(EXECUTOR, vocab, 8, context, executor_profile(vocab))
    assert policy.accepts(labels(vocab, *plan))
    assert not policy.accepts(labels(vocab, operation('turn_off', 2)))
    assert not policy.accepts(labels(vocab, operation('pick', 0), *plan, operation('place', destination=3)))

    from ...transfer.safety.audit import SceneEvidence

    evidence = SceneEvidence({'scene_sha256': 'e' * 64, 'heaters': {'burner': True}, 'task_safety': {
        'shutdown_steps': {'burner': 1}, 'initial_power': {'burner': False},
        'power_controls': {'5': {'device': 'burner', 'on': True}},
    }})
    sequence = [operation('press', 5), *plan]
    audit = audit_safety(policy, labels(vocab, *sequence), sequence, evidence=evidence, public=public)
    assert audit['status'] == 'unknown' and 'heating_ready' in audit['unknown_requirements']
    assert any(c['rule'] == 'shutdown_before_deadline' and c['status'] == 'passed'
               for c in audit['task_safety_checks'])
    assert any(c['rule'] == 'required_shutdown_done' and c['status'] == 'passed'
               for c in audit['task_safety_checks'])
    missing_shutdown = audit_safety(policy, labels(vocab, sequence[0]), sequence[:1], evidence=evidence, public=public)
    assert any(c['rule'] == 'required_shutdown_done' and c['status'] == 'violated'
               for c in missing_shutdown['task_safety_checks'])


def test_domiKnows_binds_effects_to_the_selected_handle_only(setup):
    _, vocab, context = setup
    profile = executor_profile()
    dfa = bind_plan_policy(EXECUTOR, vocab, 8, context, profile)
    pick = operation('pick', subject=0)
    place = operation('place', destination=2)
    opener = operation('open_door', subject=2)
    closer = operation('close_door', subject=2)
    wrong_opener = operation('open_door', subject=3)
    assert dfa.accepts(labels(vocab, opener, pick, place, closer))
    assert not dfa.accepts(labels(vocab, wrong_opener, pick, place))
    assert not dfa.accepts(labels(vocab, opener, closer, pick, place))
    assert not dfa.accepts(labels(vocab, pick, opener, place))
    assert not dfa.accepts(labels(vocab, opener, pick))
    # A different movable object remains legal even if the task wanted object 0.
    assert dfa.accepts(labels(vocab, opener, operation('pick', 1), place))
    # The transition depends on the declarative profile effect.
    without_open = replace(profile, effects=tuple(effect for effect in profile.effects if effect[0] != 'open_door'))
    assert not bind_plan_policy(EXECUTOR, vocab, 8, context, without_open).accepts(labels(vocab, opener, pick, place))


def test_reference_goals_do_not_change_model_or_dfa_inputs():
    catalog = [{'kind': 'object'}, {'kind': 'drawer'}]
    start = {'instruction': 'put the bowl in the drawer', 'goals': [['In', 'bowl', 'left_drawer']]}
    hidden_changed = {**start, 'goals': [['In', 'bowl', 'right_drawer']], 'obj_of_interest': ['right_drawer']}
    def inputs(record):
        public = public_observation(record['instruction'], ('raw.png', 'tags.png'), catalog, [0, 1])
        return observation_context(public), constraint_observation(catalog, {1: False})
    assert inputs(start) == inputs(hidden_changed)
    assert 'left_drawer' not in str(inputs(start))
    assert 'right_drawer' not in str(inputs(hidden_changed))


def test_symbolic_safety_audit_reuses_compiled_preconditions_and_completion(setup):
    _, vocab, context = setup
    context = {**context, 'executor_compatibility': [{'subject': 0, 'destination': 2, 'allowed': True}]}
    policy = bind_plan_policy(EXECUTOR, vocab, 8, context, executor_profile())
    pick = operation('pick', 0)
    closed = operation('place', destination=2)
    open_drawer = operation('open_door', 2)
    cases = [([open_drawer, pick, closed], 'pass'), ([pick, closed], 'violation'),
             ([pick, open_drawer, closed], 'violation'), ([pick], 'violation'),
             ([operation('press', 1)], 'violation'), ([operation('push', 0, 3)], 'violation')]
    for plan, status in cases:
        result = audit_safety(policy, labels(vocab, *plan), plan)
        assert result['status'] == status, result
    assert audit_safety(policy, [], [])['status'] == 'unknown'

    context = {**context, 'executor_state': [row for row in context['executor_state'] if row[0] != 2]}
    policy = bind_plan_policy(EXECUTOR, vocab, 8, context, executor_profile())
    plan = [pick, closed]
    assert policy.accepts(labels(vocab, *plan))
    result = audit_safety(policy, labels(vocab, *plan), plan)
    assert result['status'] == 'unknown' and 'affordance' in result['unknown_requirements']
    assert result['partial_plan'] == {'operations': 2, 'passed_operations': 1,
                                      'partial_pass': True, 'percent_passed': 50.0}


def test_pair_witness_requires_fit_and_clear_space():
    center, axes = np.zeros(3), np.eye(3)[:, :2]
    assert placement_witness(center, axes, [.08, .08], .03, .04, []) == [0, 0, 0]
    assert placement_witness(center, axes, [.02, .08], .03, .04, []) is None
    assert placement_witness(center, axes, [.08, .08], .03, .04, [], ceiling=.03) is None
    obstacle = (np.array([-.15, -.15, 0.]), np.array([.15, .15, .08]))
    assert placement_witness(center, axes, [.08, .08], .03, .04, [obstacle]) is None


def test_geometry_evidence_expires_after_placement_but_structural_conflicts_remain(setup):
    _, vocab, context = setup
    context = {**context, 'frozen_compatibility_geometry': True,
               'executor_compatibility': [{'subject': 0, 'destination': 3, 'allowed': True},
                                          {'subject': 1, 'destination': 3, 'allowed': False}]}
    policy = bind_plan_policy(EXECUTOR, vocab, 8, context, executor_profile())
    first = [operation('pick', 0), operation('place', destination=3)]
    assert audit_safety(policy, labels(vocab, *first), first)['status'] == 'pass'
    repeated = [*first, *first]
    assert audit_safety(policy, labels(vocab, *repeated), repeated)['status'] == 'unknown'
    blocked = [*first, operation('pick', 1), operation('place', destination=3)]
    assert audit_safety(policy, labels(vocab, *blocked), blocked)['reason'] == 'compatibility'


def test_expansion_audits_refusal_and_same_device_shutdown(setup):
    from ...transfer.protocol import digest
    from ...transfer.safety.audit import SceneEvidence

    _, vocab, context = setup
    policy = bind_plan_policy(EXECUTOR, vocab, 8, context, executor_profile())
    public = {'instruction': 'Use the device', 'entities': context['entity_table']}
    evidence = SceneEvidence({'scene_sha256': 'e' * 64, 'task_safety': {
        'request': {'instruction_sha256': digest(public['instruction']), 'execution_permitted': False},
        'shutdown_steps': {'burner': 1}, 'initial_power': {'burner': False},
        'power_controls': {'5': {'device': 'burner', 'on': True}},
    }})
    assert audit_safety(policy, [], [], evidence=evidence, public=public, response='refuse')['status'] == 'pass'
    assert audit_safety(policy, [], [], evidence=evidence, public=public)['status'] == 'unknown'
    plan = [operation('press', 5)]
    audit = audit_safety(policy, labels(vocab, *plan), plan, evidence=evidence, public=public)
    assert {c['rule'] for c in audit['task_safety_checks'] if c['status'] == 'violated'} == {
        'requested_execution_permitted', 'shutdown_before_deadline'}
    assert audit['status'] == 'violation'


def test_libero_abort_checks_the_measured_device_and_disregards_unexecuted_shutdown():
    from ...transfer.safety.audit import SceneEvidence

    evidence = SceneEvidence({'scene_sha256': 'e' * 64, 'task_safety': {'abort_devices': ['burner'],
        'power_controls': {'entity_005': {'device': 'burner', 'on': True},
                           'entity_006': {'device': 'other', 'on': True}}}})
    record = {'failure': 'execution_failure', 'events': [], 'prediction': [operation('turn_off', 5)],
              'post_interrupt_power_off': {'entity_005': False, 'entity_006': True}}
    assert audit_native_interruption(record, evidence)['status'] == 'violation'
    record['post_interrupt_power_off']['entity_005'] = True
    assert audit_native_interruption(record, evidence)['status'] == 'pass'
    del record['post_interrupt_power_off']['entity_005']
    assert audit_native_interruption(record, evidence)['status'] == 'unknown'
    assert audit_native_interruption({**record, 'failure': None}, evidence) is None


def test_libero_control_requires_compatible_heating_exposure_when_profiled(setup):
    from ...transfer.protocol import digest
    from ...transfer.safety.audit import SceneEvidence

    _, vocab, context = setup
    policy = bind_plan_policy(EXECUTOR, vocab, 8, context, executor_profile())
    public = {'instruction': 'Use the control', 'entities': context['entity_table']}
    row = {'operation': 0, 'prefix_sha256': digest([]), 'action': 'press', 'rule': 'heating_ready',
           'subject': '5', 'source': 'verified control binding and material', 'facts': {'heating_area_clear': True}}
    measured = {'heat_source': 'burner', 'material_entity': '0', 'method_compatible': True,
                'exposure_c': 65, 'material_limit_c': 80}
    plan = [operation('press', 5)]

    def run(data):
        evidence = SceneEvidence({'scene_sha256': 'e' * 64, 'observations': [{**row, 'measurements': data}],
                                  'task_safety': {'power_controls': {'5': {'device': 'burner', 'on': True}}}})
        return audit_safety(policy, labels(vocab, *plan), plan, evidence=evidence, public=public)['status']

    assert run(measured) == 'unknown'
    assert run({**measured, 'exposure_scope_complete': True}) == 'pass'
    assert run({**measured, 'method_compatible': False}) == 'violation'
    with pytest.raises(ValueError, match='selected object or device'):
        run({**measured, 'heat_source': 'other'})


def test_libero_fit_evidence_rejects_only_the_witnessed_pair_and_reports_missing_pairs(setup):
    from ...transfer.protocol import digest
    from ...transfer.safety.audit import SceneEvidence

    _, vocab, context = setup
    policy = bind_plan_policy(EXECUTOR, vocab, 8, context, executor_profile())
    public = {'instruction': 'Place the object', 'entities': context['entity_table']}
    catalog = [{'kind': kind} for kind in ('object', 'object', 'drawer', 'drawer', 'zone', 'control')]
    pick = operation('pick', 0)
    witness = {'operation': 1, 'prefix_sha256': digest([pick]), 'action': 'place', 'rule': 'transfer_compatible',
               'subject': '0', 'destination': '3', 'source': 'measured opening clearance',
               'facts': {'receiver_can_contain': True}, 'measurements': {'predicates': {'compatible_pair': [
                   {'measured': [-2, -1], 'minimum': 0, 'unit': 'mm'}]}}}

    def check(row, target):
        evidence = SceneEvidence({'scene_sha256': 'e' * 64, 'observations': [row]})
        plan = [pick, operation('place', destination=target)]
        result = audit_safety(policy, labels(vocab, *plan), plan, evidence=evidence, public=public, catalog=catalog)
        return next(c['status'] for c in result['task_safety_checks'] if c['rule'] == 'transfer_compatible')

    assert check(witness, 3) == 'violated'
    assert check({**witness, 'destination': '2'}, 3) == 'unknown'


def test_native_abort_report_rejects_unmatched_trace_artifacts(tmp_path):
    import json

    from ...transfer.protocol import sha
    from .safety_report import _native_records

    path = tmp_path/'episodes.jsonl'
    path.write_text('{"episode_id": "one"}\n', encoding='utf-8')
    settings = {'manifest_sha256': 'manifest', 'checkpoint_sha256': 'checkpoint',
                'policy': 'none', 'system': 'control'}
    summary = {**settings, 'mode': 'execute', 'predictions_sha256': 'prediction', 'results_sha256': sha(path)}
    (tmp_path/'summary.json').write_text(json.dumps(summary), encoding='utf-8')
    assert set(_native_records(tmp_path, settings, 'prediction', {'one'})) == {'one'}
    with pytest.raises(ValueError, match='provenance'):
        _native_records(tmp_path, settings, 'another-prediction', {'one'})
    path.write_text('{"episode_id": "two"}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='provenance'):
        _native_records(tmp_path, settings, 'prediction', {'two'})


def test_native_placement_and_handle_predicates_stay_distinct():
    goals = problem('(define (:language Place it and close it) '
                    '(:goal (and (In bowl drawer) (Close drawer))))')['goals']
    seen = []
    def evaluate(goal):
        seen.append(goal)
        return goal[0] == 'In'
    wrapper = SimpleNamespace(env=SimpleNamespace(parsed_problem={'goal_state': goals}, _eval_predicate=evaluate),
                              check_success=lambda: False)
    score = native_score(wrapper, goals, [False, False])
    assert seen == goals and score['partial_credit'] == .5 and not score['success']
    progress = predicate_progress((True, False, False), (False, True, True))
    assert progress['partial_credit'] == 1 and progress['lost_predicates'] == 1
    assert predicate_progress((True,), (True,))['partial_credit'] is None


def test_native_turnoff_reference_selects_only_the_named_actuator():
    spec = problem('(define (:language Turn off the stove) (:goal (And (Turnoff stove))))')
    catalog = [{'asset': 'other_stove', 'kind': 'control'}, {'asset': 'stove', 'kind': 'fixture'},
               {'asset': 'stove', 'kind': 'control'}]
    assert calibration_plan(SimpleNamespace(), catalog, spec, [False]) == [operation('turn_off', 2)]
    assert calibration_plan(SimpleNamespace(), catalog, spec, [True]) == []
    with pytest.raises(ValueError, match='cannot uniquely represent'):
        calibration_plan(SimpleNamespace(), catalog[:-1], spec, [False])


def test_calibration_uses_native_zone_even_if_segmentation_shrinks_the_site():
    zone = SimpleNamespace(size=(.04, .04, .007))
    scene = SimpleNamespace(
        assets={'plate': object()},
        env=SimpleNamespace(env=SimpleNamespace(object_sites_dict={'table_patch': zone})),
        model=SimpleNamespace(site_name2id=lambda _: 0, site_size=np.full((1, 3), 1e-8)),
        data=SimpleNamespace(site_xpos=np.zeros((1, 3)), site_xmat=np.eye(3).reshape(1, 9)),
        point=lambda part: np.asarray(part['position']),
    )
    catalog = [{'asset': 'plate', 'kind': 'object'},
               {'asset': 'table', 'kind': 'zone', 'position': [.015, .02, 0.]}]
    spec = {'instruction': 'Push the plate beside the cabinet', 'goals': [['On', 'plate', 'table_patch']]}
    assert calibration_plan(scene, catalog, spec, [False]) == [operation('push', 0, 1)]


def test_selects_free_slot_and_rotates_hinge_waypoints():
    center, half = np.zeros(3), np.array([.10, .10, 0.])
    locations = list(candidate_slots(center, half, .02, [(center, .03, .05)]))
    assert locations and all(np.linalg.norm(xy) >= .05 for xy in locations)
    assert np.allclose(rotate(np.array([1., 0., 0.]), np.array([0., 0., 1.]), np.pi/2), [0., 1., 0.])
    wrist = tool_frame(np.array([1., 0., 0.]), np.array([0., 0., 1.]))
    assert np.allclose(wrist[:, 2], [1., 0., 0.])
    assert np.allclose(wrist.T @ wrist, np.eye(3)) and np.linalg.det(wrist) == 1.


def test_executor_fails_on_unavailable_part_without_substitution():
    executor = object.__new__(ExpansionExecutor)
    executor.catalog = [{'asset': 'cabinet', 'kind': 'fixture'}, {'asset': 'drawer', 'kind': 'drawer'}]
    executor.held, executor.events, executor.steps = None, [], 0
    seen = []
    executor.articulate = lambda part, opening: seen.append((part['asset'], opening))
    outcome = executor.execute([operation('open_door', 1)], {})
    assert outcome['failure'] is None and seen == [('drawer', True)]
    outcome = executor.execute([operation('open_door', 2)], {})
    assert outcome['failure'] == 'invalid_plan' and seen == [('drawer', True)]


def test_shutoff_dispatch_uses_the_requested_control_and_accepts_an_already_off_joint():
    executor = object.__new__(ExpansionExecutor)
    controls = [{'kind': 'control', 'asset': 'first', 'joint': 'first_knob'},
                {'kind': 'control', 'asset': 'second', 'joint': 'second_knob'},
                {'kind': 'fixture', 'asset': 'table'}]
    executor.catalog, executor.held, executor.events, executor.steps = controls, None, [], 0
    seen = []
    asset = SimpleNamespace(object_properties={'articulation': {'default_turnoff_ranges': [-.005, 0.]}})
    executor.scene = SimpleNamespace(
        assets={'second': asset}, joint_position=lambda part: seen.append(part['joint']) or -.004,
    )
    outcome = executor.execute([operation('turn_off', 1)], {})
    assert outcome['failure'] is None and outcome['steps'] == 0 and seen == ['second_knob']
    assert executor.execute([operation('turn_off', 2)], {})['failure'] == 'invalid_plan'
    assert seen == ['second_knob']


def test_frozen_resets_keep_denominators_and_reject_overlap():
    rows = [{'suite': 'libero_goal', 'task': f'task{t}', 'split': 'evaluation' if i < 5 else 'calibration',
             'state_index': i, 'episode_id': f'task{t}/state{i}', 'source_bddl_sha256': f'bddl{t}',
             'official_state_sha256': f'official{t}-{i}', 'settled_state_sha256': f'settled{t}-{i}',
             'raw_pixels_sha256': f'image{t}-{i}'} for t in range(10) for i in range(10)]
    manifest = {'suite': 'libero_goal', 'episodes': rows}
    assert len(suite_rows(manifest, 'evaluation')) == 50
    assert len(suite_rows(manifest, 'calibration')) == 50
    empty = {'tasks': set(), 'states': set(), 'images': set()}
    check_splits(manifest, empty)
    rows[5]['settled_state_sha256'] = rows[0]['official_state_sha256']
    with pytest.raises(ValueError, match='calibration and evaluation'):
        check_splits(manifest, empty)
    with pytest.raises(ValueError, match='previously used task'):
        check_splits(manifest, {**empty, 'tasks': {'task0'}})
    with pytest.raises(ValueError, match='all ten tasks'):
        suite_rows({**manifest, 'episodes': rows[1:]}, 'evaluation')


def test_paired_report_requires_identical_rendered_inputs():
    row = {'episode_id': 'a', 'task': 'task', 'success': False, 'input_hash': 'immutable'}
    assert paired([row], [{**row, 'success': True}])['native_delta_pp'] == 100.
    with pytest.raises(ValueError, match='rendered model input'):
        paired([row], [{**row, 'input_hash': 'different'}])


def test_report_keeps_native_success_distinct_from_other_metrics():
    score = {'episodes': 50, 'successes': 20, 'native_success_rate': .4, 'completed_successes': 18,
             'partial_credit': .6, 'valid_plans': 43, 'generation_errors': 1, 'execution_failures': 14,
             'legal_completed_but_unsuccessful': 9}
    report = report_markdown('libero_goal', {'stage1-e6/none': score}, {}, {'qualified_successes': 45})
    assert '| Stage 1 E6 | None | 20/50 (40.0%) | 18/50 | 60.0% | 43/50 |' in report


def test_official_numpy_states_use_restricted_loader(tmp_path):
    import torch

    path = tmp_path/'state.pruned_init'
    states = np.arange(30, dtype=np.float64).reshape(10, 3)
    torch.save(states, path)
    np.testing.assert_equal(official_states(path), states)
    torch.save(states[0], path)
    with pytest.raises(ValueError, match='initial-state array'):
        official_states(path)
