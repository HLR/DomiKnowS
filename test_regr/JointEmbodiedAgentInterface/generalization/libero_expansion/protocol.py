"""Expansion-only plan and observation contracts shared by all conditions."""

from dataclasses import replace
from collections import Counter

from ..executor_policy import Action, DESTINATION, EXECUTOR, ExecutorProfile, SUBJECT

SUITES = ('libero_goal', 'libero_10')
POLICIES = ('none', EXECUTOR)
SYSTEMS = ('stage1-e6', 'reinforce-e3')
HORIZON = 1000
MAX_OPERATIONS = 12
LABEL_BUDGET = 61
MAX_ENTITIES = 64
PROTOCOL = 'libero-goal-long-image-instruction-v1'

SKILLS = {
    'pick': (SUBJECT,),
    'place': (DESTINATION,),
    'open_door': (SUBJECT,),
    'close_door': (SUBJECT,),
    'press': (SUBJECT,),
    'push': (SUBJECT, DESTINATION),
}
EXECUTOR_SKILLS = {**SKILLS, 'turn_off': (SUBJECT,)}


def action_schema(vocabulary=None):
    """Advertise shutoff only when the checkpoint owns its distinct action label."""
    if vocabulary is not None and 'turn_off' in vocabulary.skills:
        return EXECUTOR_SKILLS
    return SKILLS


def expansion_vocabulary(saved):
    if not set(SKILLS) <= set(saved.skills) or not {SUBJECT, DESTINATION} <= set(saved.argument_keys):
        raise ValueError('checkpoint is missing existing expansion action/argument labels')
    signatures = {**saved.skill_argument_map, 'push': SKILLS['push']}
    if any(signatures.get(name) != roles for name, roles in action_schema(saved).items()):
        raise ValueError('checkpoint action signatures differ from the expansion codec')
    updated = replace(saved, skill_arguments=tuple(sorted(signatures.items())),
                      optional_skill_arguments=tuple((name, roles) for name, roles in
                                                     saved.optional_skill_arguments if name != 'push'))
    if updated.tokens != saved.tokens:
        raise ValueError('expansion codec changed checkpoint label indices')
    return updated


def operations(vocabulary, labels, count):
    from test_regr.VLABenchAgentInterface.plan_codec import labels_to_plan, plan_to_tokens
    from types import SimpleNamespace

    if not labels or labels[-1] != vocabulary.eos_label:
        raise ValueError('generation exhausted its label budget before EOS')
    plan = labels_to_plan(labels, vocabulary)
    world = SimpleNamespace(skill_arguments=vocabulary.skill_argument_map,
                            optional_skill_arguments=dict(vocabulary.optional_skill_arguments))
    if (not plan or len(plan) > MAX_OPERATIONS or
            any(type(pointer) is not int or not 0 <= pointer < count
                for op in plan for pointer in op['params'].values()) or
            plan_to_tokens(plan, None, world=world) != [vocabulary.token_for_label(label) for label in labels]):
        raise ValueError('invalid operation labels or entity pointer')
    return plan


def executor_profile(vocabulary=None):
    hand = ('hand_empty', '$hand')
    access = ('accessible', '$subject')
    powered = ('activated', '$subject')
    shutoff = 'turn_off' in action_schema(vocabulary)
    return ExecutorProfile((
        Action('pick', SKILLS['pick'], grasp=True, requires_empty=True,
               affordances=((SUBJECT, 'graspable'),)),
        Action('place', SKILLS['place'], requires_held=True, release=True,
               affordances=((DESTINATION, 'can_place'),),
               preconditions=(('accessible', DESTINATION),)),
        Action('open_door', SKILLS['open_door'], requires_empty=True,
               affordances=((SUBJECT, 'articulated'),)),
        Action('close_door', SKILLS['close_door'], requires_empty=True,
               affordances=((SUBJECT, 'articulated'),)),
        Action('press', SKILLS['press'], requires_empty=True,
               affordances=((SUBJECT, 'control'),)),
        *((Action('turn_off', EXECUTOR_SKILLS['turn_off'], requires_empty=True,
                  affordances=((SUBJECT, 'control'),)),) if shutoff else ()),
        Action('push', SKILLS['push'], requires_empty=True,
               affordances=((SUBJECT, 'pushable'), (DESTINATION, 'push_zone'))),
    ), capacities=(('right', 1),), initial_holdings=(('right', None),), effects=(
        ('pick', (), (hand,), ()),
        ('place', (hand,), (), ()),
        ('open_door', (access,), (), ()),
        ('close_door', (), (access,), ()),
        ('press', (powered,), (), ()),
        *((('turn_off', (), (powered,), ()),) if shutoff else ()),
    ), terminal_facts=(('hand_empty', 'right'),))


def operation(name, subject=None, destination=None):
    return {'name': name, 'params': {role: pointer for role, pointer in
                                    ((SUBJECT, subject), (DESTINATION, destination))
                                    if pointer is not None}}


def public_observation(instruction, images, catalog, visible):
    return {'instruction': instruction, 'images': list(map(str, images)),
            'entities': [f'entity_{index:03d}' for index in range(len(catalog))],
            'visible_entity_ids': list(visible)}


def constraint_observation(catalog, state):
    props = {
        'graspable': {'object'}, 'pushable': {'object'},
        'can_place': {'object', 'surface', 'compartment', 'zone', 'drawer', 'microwave'},
        'articulated': {'drawer', 'microwave'}, 'control': {'control'}, 'push_zone': {'zone'},
    }
    return {
        'generation_static_fixture_ids': [i for i, part in enumerate(catalog) if part['kind'] != 'object'],
        'executor_properties': [[i, name, part['kind'] in kinds]
                                for i, part in enumerate(catalog) for name, kinds in props.items()],
        'executor_state': [[i, 'accessible', state[i] if part['kind'] in {'drawer', 'microwave'} else True]
                           for i, part in enumerate(catalog)
                           if part['kind'] not in {'drawer', 'microwave'} or i in state],
    }


def suite_rows(manifest, split):
    suite = manifest['suite']
    if suite not in SUITES or split not in ('evaluation', 'calibration'):
        raise ValueError('unknown expansion suite or split')
    rows = manifest['episodes']
    cases = Counter((row['task'], row['split'], row['state_index']) for row in rows)
    tasks = {task for task, _, _ in cases}
    expected = {(task, 'evaluation' if i < 5 else 'calibration', i)
                for task in tasks for i in range(10)}
    if (len(tasks) != 10 or set(cases) != expected or set(cases.values()) != {1}
            or len({r['episode_id'] for r in rows}) != 100 or any(r['suite'] != suite for r in rows)):
        raise ValueError('require all ten tasks and five disjoint official states per split')
    return [row for row in rows if row['split'] == split]


def predicate_progress(before, after):
    if not before or len(before) != len(after):
        raise ValueError('native predicate coverage changed')
    new = sum(not start and end for start, end in zip(before, after))
    unmet = len(before) - sum(before)
    return {'initial_predicates_met': sum(before), 'final_predicates_met': sum(after),
            'goal_predicates': len(before), 'new_predicates_met': new,
            'initially_unmet_predicates': unmet,
            'partial_credit': new / unmet if unmet else None,
            'lost_predicates': sum(start and not end for start, end in zip(before, after))}
