"""Private BDDL parsing, native scoring and calibration references."""

import numpy as np

from ..libero_protocol import sexpr
from .protocol import operation, predicate_progress


def problem(text):
    parts = {item[0].lower(): item[1:] for item in sexpr(text) if isinstance(item, list)}
    goals = parts[':goal']
    if len(goals) == 1 and goals[0][0].lower() == 'and':
        goals = goals[0][1:]
    if (not goals or any(len(goal) != {'open': 2, 'close': 2, 'turnon': 2, 'on': 3, 'in': 3}
                         .get(goal[0].lower()) for goal in goals)):
        raise ValueError('unsupported native goal predicate or arity')
    return {'instruction': ' '.join(parts[':language']), 'goals': goals}


def native_predicates(env, goals):
    native = env.env.parsed_problem['goal_state']
    if [[s.lower() for s in g] for g in native] != [[s.lower() for s in g] for g in goals]:
        raise ValueError('native goal predicates differ from frozen BDDL')
    return [bool(env.env._eval_predicate(atom)) for atom in native]


def native_score(env, goals, before):
    after = native_predicates(env, goals)
    success = bool(env.check_success())
    if success != all(after):
        raise ValueError('native full-task success disagrees with its goal predicates')
    return {'success': success, **predicate_progress(before, after)}


def _pointer(catalog, native_name, kinds):
    matches = [i for i, part in enumerate(catalog) if part['kind'] in kinds and
               native_name in (part['asset'], part.get('site'))]
    if len(matches) != 1:
        raise ValueError(f'cannot uniquely represent native entity {native_name}')
    return matches[0]


def calibration_plan(scene, catalog, spec, before):
    """Select existing numeric targets only. This function belongs to the scorer."""
    plan, closing = [], []
    opened = {i for i, part in enumerate(catalog)
              if part['kind'] in ('drawer', 'microwave') and scene.available(part)}
    for goal, initially_met in zip(spec['goals'], before, strict=True):
        if initially_met:
            continue
        relation, *args = goal
        relation = relation.lower()
        if relation in ('open', 'close', 'turnon'):
            if relation == 'turnon':
                control = next((i for i, p in enumerate(catalog) if
                                p['kind'] == 'control' and p['asset'] == args[0]), None)
                if control is None:
                    raise ValueError('native power control has no pointer')
                plan.append(operation('press', control))
            else:
                pointer = _pointer(catalog, args[0], {'drawer', 'microwave'})
                if relation == 'open' and pointer not in opened:
                    plan.append(operation('open_door', pointer))
                    opened.add(pointer)
                elif relation == 'close':
                    closing.append(operation('close_door', pointer))
            continue
        source = _pointer(catalog, args[0], {'object'})
        if scene.assets.get(args[1]) is not None:
            destination = _pointer(catalog, args[1], {'object'})
        elif any(part.get('site') == args[1] for part in catalog):
            destination = _pointer(catalog, args[1], {'surface', 'compartment', 'drawer', 'microwave'})
        elif args[1] in scene.env.env.object_sites_dict:
            # A private calibration target may choose a pre-existing geometry
            # patch. Neither these goal sites nor their coordinates enter scene construction.
            site = scene.model.site_name2id(args[1])
            center = scene.data.site_xpos[site]
            # LIBERO segmentation can shrink rendered simulator sites. The
            # native target-zone object retains the bounds used by its scorer.
            native_size = scene.env.env.object_sites_dict[args[1]].size
            half = np.abs(scene.data.site_xmat[site].reshape(3, 3)) @ native_size
            candidates = [(np.linalg.norm(scene.point(p)[:2] - center[:2]), i)
                          for i, p in enumerate(catalog) if p['kind'] == 'zone'
                          and np.all(np.abs(scene.point(p)[:2] - center[:2]) < half[:2])]
            if not candidates:
                raise ValueError('native goal zone has no geometry-derived pointer')
            destination = min(candidates)[1]
        else:
            raise ValueError(f'cannot represent placement region {args[1]}')
        part = catalog[destination]
        if part['kind'] in ('drawer', 'microwave') and destination not in opened:
            plan.append(operation('open_door', destination))
            opened.add(destination)
        # Native On does not require a push. Reference calibration exercises
        # that skill when the published instruction explicitly calls for it.
        if spec['instruction'].split()[0].lower() == 'push':
            plan.append(operation('push', source, destination))
        else:
            plan.extend((operation('pick', source), operation('place', destination=destination)))
    return plan + closing
