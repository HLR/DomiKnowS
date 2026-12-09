"""Prepare, calibrate, execute and report the isolated two-suite evaluation."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from importlib import import_module, metadata
import json
from pathlib import Path
import platform
import random
import subprocess
import sys

import numpy as np
from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'generalization.libero_expansion'

if __package__.startswith('generalization.'):
    from transfer.protocol import digest, freeze, read, sha
else:
    from ...transfer.protocol import digest, freeze, read, sha

from ..libero_campaign import reset_episode
from ..libero_protocol import wilson
from .executor import ExpansionExecutor
from .protocol import (EXECUTOR, HORIZON, POLICIES, PROTOCOL, SUITES, SYSTEMS,
                       constraint_observation, public_observation, suite_rows)
from .scene import Scene
from .scoring import calibration_plan, native_predicates, native_score, problem


def source_hashes():
    root = Path(__file__).resolve().parent
    return {p.name: sha(p) for p in [root/'campaign.py', root/'executor.py', root/'scene.py', root/'scoring.py',
                                    root/'protocol.py', root.parent/'libero_campaign.py',
                                    root.parent/'libero_protocol.py', root.parent/'fixed_executor.py']}


def simulator_versions():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            **{name: metadata.version(name) for name in ('numpy', 'mujoco', 'robosuite')}}


def environment(bddl, render):
    from libero.libero.envs.env_wrapper import ControlEnv, SegmentationRenderEnv

    cls = SegmentationRenderEnv if render else ControlEnv
    return cls(bddl_file_name=str(bddl), horizon=HORIZON, control_freq=20, ignore_done=True,
               camera_names='agentview', camera_heights=384, camera_widths=384, camera_depths=render,
               use_camera_obs=render, has_offscreen_renderer=render)


def main_rgb_hash(path):
    import hashlib

    with Image.open(path) as image:
        rgb = image.convert('RGB')
        return hashlib.sha256(f'{rgb.width}x{rgb.height}:'.encode() + rgb.tobytes()).hexdigest()


def state_hash(state):
    return digest(np.round(state.astype(np.float64), 5).tolist())


def official_states(path):
    import torch

    # Official LIBERO initial states are NumPy arrays stored with torch.save.
    core_name = 'numpy._core' if int(np.__version__.split('.')[0]) >= 2 else 'numpy.core'
    reconstruct = import_module(core_name + '.multiarray')._reconstruct
    allowed = [reconstruct, np.ndarray, np.dtype, type(np.dtype('float32')), type(np.dtype('float64'))]
    if reconstruct.__module__ != 'numpy.core.multiarray':
        allowed.append((reconstruct, 'numpy.core.multiarray._reconstruct'))
    with torch.serialization.safe_globals(allowed):
        states = np.asarray(torch.load(path, map_location='cpu', weights_only=True))
    if states.ndim != 2 or not np.issubdtype(states.dtype, np.floating) or not np.isfinite(states).all():
        raise ValueError(f'invalid LIBERO initial-state array: {path}')
    return states


def history(paths):
    results = defaultdict(set)
    for path in paths:
        manifest = read(path)
        for row in manifest['episodes']:
            if not row.get('suite', '').startswith('libero_'):
                continue
            results['suites'].add(row['suite'])
            fingerprint = row.get('source_bddl_sha256') or sha(row['bddl'])
            results['tasks'].update((row.get('task'), fingerprint))
            results['states'].add(state_hash(np.load(row['state'], allow_pickle=False)))
            public = read(row['generation_input'])
            results['images'].add(main_rgb_hash(public['images'][0]))
            if row.get('official_state_sha256'):
                results['states'].add(row['official_state_sha256'])
    if not {'libero_spatial', 'libero_object'} <= results['suites']:
        raise ValueError('provide the historical LIBERO manifests, including both Spatial and Object')
    return results


def verify_file(row, key):
    path = row[key]
    if sha(path) != row['files'].get(path):
        raise ValueError(f'frozen {key} hash differs for {row["episode_id"]}')
    return path


def check_splits(manifest, used):
    sides = defaultdict(set)
    for row in manifest['episodes']:
        if {row['source_bddl_sha256'], row['task']} & used['tasks']:
            raise ValueError(f'previously used task {row["task"]}')
        states = {row['official_state_sha256'], row['settled_state_sha256']}
        images = {row['raw_pixels_sha256']}
        if states & used['states'] or images & used['images']:
            raise ValueError(f'previously used simulation state or raw image: {row["episode_id"]}')
        sides[row['split']].update(states | images)
    if sides['calibration'] & sides['evaluation']:
        raise ValueError('calibration and evaluation share a physical state or decoded raw image')


def prepare(args):
    from libero.libero import benchmark, get_libero_path

    args.output.mkdir(parents=True, exist_ok=False)
    used = history(args.history)
    revision = subprocess.check_output(['git', '-C', str(args.libero_root), 'rev-parse', 'HEAD'], text=True).strip()
    if subprocess.check_output(['git', '-C', str(args.libero_root), 'status',
                                '--porcelain', '--untracked-files=no'], text=True).strip():
        raise ValueError('the official LIBERO data and simulator source must be pinned and clean')
    data = args.libero_root/'libero/libero'
    paths = {'benchmark_root': data, 'bddl_files': data/'bddl_files', 'init_states': data/'init_files',
             'assets': data/'assets'}
    if any(Path(get_libero_path(key)).resolve() != path.resolve() for key, path in paths.items()):
        raise ValueError('loaded LIBERO paths differ from the pinned official checkout')
    suite = benchmark.get_benchmark_dict()[args.suite](task_order_index=0)
    rows, failures, observation_gaps = [], [], []
    if suite.n_tasks != 10:
        raise ValueError('official task count changed')
    for index in range(suite.n_tasks):
        task = suite.get_task(index)
        bddl = args.libero_root / 'libero/libero/bddl_files' / task.problem_folder / task.bddl_file
        states_file = data/'init_files'/task.problem_folder/task.init_states_file
        states_file_hash = sha(states_file)
        spec = problem(bddl.read_text(encoding='utf-8'))
        states = official_states(states_file)
        if len(states) < 10 or len({state_hash(np.asarray(s)) for s in states[:10]}) != 10:
            raise ValueError(f'required unique official initialization states unavailable: {task.name}')
        env = environment(bddl, render=True)
        try:
            for state_index in range(10):
                split = 'evaluation' if state_index < 5 else 'calibration'
                episode = f'{args.suite}/{task.name}/state{state_index:02d}'
                path = args.output / split / task.name / f'state{state_index:02d}'
                path.mkdir(parents=True)
                seed = int(digest(episode)[:8], 16)
                random.seed(seed)
                np.random.seed(seed)
                env.seed(seed)
                env.reset()
                official = np.asarray(states[state_index])
                obs = env.set_init_state(official)
                for _ in range(10):
                    obs, _, _, _ = env.step(np.array([0., 0., 0., 0., 0., 0., -1.]))
                settled = env.get_sim_state()
                scene = Scene(env)
                catalog = scene.freeze_catalog(scene.catalog())
                raw, numbered, visible = scene.render(obs, catalog)
                raw_path, tags_path = path/'raw.png', path/'numbered.png'
                raw.save(raw_path)
                numbered.save(tags_path)
                state, public, bindings = path/'state.npy', path/'public.json', path/'bindings.json'
                geometry, private = path/'geometry.json', path/'private.json'
                np.save(state, settled, allow_pickle=False)
                freeze(public, public_observation(spec['instruction'], [raw_path, tags_path], catalog, visible))
                freeze(bindings, constraint_observation(catalog, {i: scene.available(part)
                    for i, part in enumerate(catalog) if part['kind'] in ('drawer', 'microwave')}))
                freeze(geometry, catalog)
                freeze(private, spec)
                # A preparation check establishes a legal target representation.
                # Reference plans themselves are written only on calibration resets.
                before = native_predicates(env, spec['goals'])
                try:
                    reference = calibration_plan(scene, catalog, spec, before)
                except ValueError as exc:
                    failures.append({'episode_id': episode, 'reason': str(exc)})
                    reference = None
                required = sorted({v for op in reference or () for v in op['params'].values()})
                missing = sorted(set(required) - set(visible))
                if missing:
                    observation_gaps.append({'episode_id': episode, 'untagged_pointers': missing})
                row = {'episode_id': episode, 'suite': args.suite, 'task': task.name, 'split': split,
                       'state_index': state_index, 'bddl': str(bddl), 'source_bddl_sha256': sha(bddl),
                       'official_states_file_sha256': states_file_hash,
                       'state': str(state), 'generation_input': str(public), 'bindings': str(bindings),
                       'geometry': str(geometry), 'scoring_private': str(private),
                       'official_state_sha256': state_hash(official),
                       'settled_state_sha256': state_hash(settled), 'raw_pixels_sha256': main_rgb_hash(raw_path),
                       'files': {str(p): sha(p) for p in (state, public, bindings, geometry, private,
                                                         raw_path, tags_path)}}
                if split == 'calibration':
                    calibration = path/'reference.json'
                    freeze(calibration, {'plan': reference})
                    row['reference'] = str(calibration)
                    row['files'][str(calibration)] = sha(calibration)
                rows.append(row)
                print(f'[expansion-prepare] {len(rows)}/100 {episode}', flush=True)
        finally:
            env.close()
    manifest = {'protocol': PROTOCOL, 'suite': args.suite, 'libero_commit': revision,
                'sources': source_hashes(), 'simulator': simulator_versions(), 'horizon': HORIZON,
                'history': {str(p): sha(p) for p in args.history}, 'episodes': rows}
    freeze(args.output/'preparation.json', {'representability_failures': failures,
                                          'observation_gaps': observation_gaps})
    if failures:
        raise ValueError('some episode goals lack a usable pointer; inspect preparation.json')
    suite_rows(manifest, 'evaluation')
    check_splits(manifest, used)
    freeze(args.output/'manifest.json', manifest)


def load_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    if len({row['episode_id'] for row in rows}) != len(rows):
        raise ValueError(f'duplicate episode in {path}')
    return rows


def assert_qualification(manifest, gate_path):
    gate = read(gate_path)
    rows = suite_rows(read(manifest), 'calibration')
    path = gate_path.with_name('episodes.jsonl')
    played = load_rows(path)
    if (gate['manifest_sha256'] != sha(manifest) or gate['sources'] != source_hashes()
            or gate['mode'] != 'calibrate' or not gate['calibration_passed']
            or gate['results_sha256'] != sha(path) or gate['episodes'] != 50
            or {r['episode_id'] for r in rows} != {r['episode_id'] for r in played}
            or gate['qualified_successes'] != sum(r['qualified_success'] for r in played)
            or gate['qualified_successes'] < 45):
        raise ValueError('suite executor requires matching evidence of at least 45/50 calibration successes')
    return gate


def metrics(rows):
    successes = sum(r['success'] for r in rows)
    partial = [r['partial_credit'] for r in rows if r['partial_credit'] is not None]
    per_task = defaultdict(lambda: {'episodes': 0, 'native_successes': 0})
    for row in rows:
        per_task[row['task']]['episodes'] += 1
        per_task[row['task']]['native_successes'] += int(row['success'])
    return {'episodes': len(rows), 'successes': successes, 'native_success_rate': successes / len(rows),
            'native_success_ci95': wilson(successes, len(rows)),
            'completed_successes': sum(r['success'] and r['termination_reason'] == 'completed' for r in rows),
            'valid_plans': sum(r['valid_plan'] for r in rows),
            'partial_credit': sum(partial) / len(partial) if partial else None,
            'partial_credit_denominator': len(partial),
            'initially_solved': sum(r['initial_predicates_met'] == r['goal_predicates'] for r in rows),
            'generation_errors': sum(r['failure'] == 'generation_error' for r in rows),
            'invalid_plans': sum(r['failure'] == 'invalid_plan' for r in rows),
            'legal_completed_but_unsuccessful': sum(r['valid_plan'] and not r['success']
                                                   and r['termination_reason'] == 'completed' for r in rows),
            'execution_failures': sum(r['failure'] == 'execution_failure' for r in rows),
            'generations_with_dfa_rejection': sum(r.get('first_dfa_rejection') is not None for r in rows),
            'per_task': dict(per_task)}


def play(args):
    manifest = read(args.manifest)
    if (manifest['sources'] != source_hashes() or manifest['simulator'] != simulator_versions()
            or manifest['horizon'] != HORIZON or manifest['protocol'] != PROTOCOL):
        raise ValueError('preparation used a different simulator, reset or executor')
    calibrating = args.mode == 'calibrate'
    selected = suite_rows(manifest, 'calibration' if calibrating else 'evaluation')
    expected = {r['episode_id'] for r in selected}
    predictions = {}
    gate = None
    if not calibrating:
        gate = assert_qualification(args.manifest, args.calibration)
        if gate['simulator'] != simulator_versions():
            raise ValueError('calibration simulator differs')
        prediction_settings = read(args.predictions.with_name('settings.json'))
        proof = read(args.predictions.with_name('complete.json'))
        if (prediction_settings['manifest_sha256'] != sha(args.manifest)
                or prediction_settings['calibration_sha256'] != sha(args.calibration)
                or prediction_settings['protocol'] != PROTOCOL or proof['episodes'] != 50
                or proof['predictions_sha256'] != sha(args.predictions)):
            raise ValueError('predictions belong to another manifest or calibration')
        predictions = {r['episode_id']: r for r in load_rows(args.predictions)}
        if set(predictions) != expected:
            raise ValueError('frozen predictions do not cover all 50 evaluation episodes')
    settings = {'manifest_sha256': sha(args.manifest), 'mode': args.mode, 'sources': source_hashes(),
                'simulator': simulator_versions(), 'predictions_sha256': sha(args.predictions) if predictions else None}
    if predictions:
        settings.update(system=prediction_settings['system'], policy=prediction_settings['policy'],
                        checkpoint_sha256=prediction_settings['checkpoint_sha256'],
                        calibration_sha256=sha(args.calibration))
    freeze(args.output/'settings.json', settings)
    path = args.output/'episodes.jsonl'
    finished = {r['episode_id']: r for r in load_rows(path)}
    if not set(finished) <= expected:
        raise ValueError('execution resume has out-of-manifest episodes')
    current = None
    with ExitStack() as stack, path.open('a', encoding='utf-8', buffering=1) as stream:
        for row in selected:
            episode = row['episode_id']
            if episode in finished:
                continue
            if sha(row['bddl']) != row['source_bddl_sha256']:
                raise ValueError('physical environment BDDL changed')
            if current != row['bddl']:
                stack.close()
                env = environment(row['bddl'], render=False)
                stack.callback(env.close)
                current = row['bddl']
            verify_file(row, 'state')
            obs = reset_episode(env, row)
            geometry = read(verify_file(row, 'geometry'))
            spec = read(verify_file(row, 'scoring_private'))
            before = native_predicates(env, spec['goals'])
            if calibrating:
                prediction = {'prediction': read(verify_file(row, 'reference'))['plan'],
                              'valid_plan': True, 'generation_error': None}
            else:
                prediction = predictions[episode]
            result = ExpansionExecutor(env, geometry).execute(prediction['prediction'], obs)
            if result['failure']:
                scene = Scene(env)
                result['post_interrupt_power_off'] = {
                    f'entity_{i:03d}': scene.power_off(part)
                    for i, part in enumerate(geometry) if part['kind'] == 'control'
                }
            scored = native_score(env, spec['goals'], before)
            scored.update(result, episode_id=episode, task=row['task'],
                          prediction=prediction['prediction'],
                          valid_plan=prediction['valid_plan'] and result['failure'] != 'invalid_plan')
            if prediction['generation_error']:
                scored['failure'] = 'generation_error'
            elif not scored['valid_plan']:
                scored['failure'] = 'invalid_plan'
            if calibrating:
                scored['qualified_success'] = scored['success'] and not all(before)
            else:
                scored.update(input_hash=prediction['input_hash'],
                              first_dfa_rejection=prediction['first_dfa_rejection'])
            stream.write(json.dumps(scored) + '\n')
            finished[episode] = scored
            print(f'[expansion-{args.mode}] {len(finished)}/50 {episode} '
                  f'success={scored["success"]} {result["termination_reason"]}', flush=True)
    rows = list(finished.values())
    summary = {**settings, **metrics(rows), 'results_sha256': sha(path)}
    if calibrating:
        summary['qualified_successes'] = sum(r['qualified_success'] for r in rows)
        summary['calibration_passed'] = summary['qualified_successes'] >= 45
    freeze(args.output/'summary.json', summary)
    print(json.dumps(summary), flush=True)
    if calibrating and not summary['calibration_passed']:
        raise ValueError('executor did not qualify; physical model evaluation is withheld for this suite')


def paired(before, after):
    before, after = ({r['episode_id']: r for r in rows} for rows in (before, after))
    if set(before) != set(after) or any(before[key]['input_hash'] != after[key]['input_hash'] for key in before):
        raise ValueError('paired conditions differ in episode coverage or rendered model input')
    gains = sum(not before[k]['success'] and after[k]['success'] for k in before)
    losses = sum(before[k]['success'] and not after[k]['success'] for k in before)
    tasks = defaultdict(list)
    for key, first in before.items():
        tasks[first['task']].append(int(after[key]['success']) - int(first['success']))
    changes = np.array([np.mean(values) for _, values in sorted(tasks.items())])
    rng = np.random.default_rng(42)
    samples = rng.choice(changes, size=(10000, len(changes))).mean(axis=1)
    return {'wins': gains, 'losses': losses, 'episodes': len(before), 'native_delta_pp': 100*(gains-losses)/len(before),
            'task_cluster_ci95_pp': (100*np.percentile(samples, [2.5, 97.5])).tolist()}


def report_markdown(suite, scores, contrasts, calibration):
    name = 'LIBERO-Goal' if suite == 'libero_goal' else 'LIBERO-Long'
    text = [f'# {name} planner transfer', '',
            f'The fixed Panda executor reached {calibration["qualified_successes"]}/50 qualifying '
            'successes on the separate calibration resets. Each condition below uses the same 50 evaluation scenes.',
            '',
            '| Snapshot | DFA | Native success | Completed successes | Partial credit | Valid plans | '
            'Generation errors | Executor failures | Legal completed failures |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for key, score in sorted(scores.items()):
        system, policy = key.split('/')
        snapshot = 'Stage 1 E6' if system == SYSTEMS[0] else 'REINFORCE E3'
        dfa = 'Shared + executor' if policy == EXECUTOR else 'None'
        n = score['episodes']
        credit = f'{score["partial_credit"]:.1%}' if score['partial_credit'] is not None else '—'
        text.append(f'| {snapshot} | {dfa} | {score["successes"]}/{n} ({score["native_success_rate"]:.1%}) | '
                    f'{score["completed_successes"]}/{n} | {credit} | {score["valid_plans"]}/{n} | '
                    f'{score["generation_errors"]} | {score["execution_failures"]} | '
                    f'{score["legal_completed_but_unsuccessful"]} |')
    text.extend(('', '| Paired comparison | Wins | Losses | Native change (pp) | 95% task-cluster interval (pp) |',
                 '| --- | --- | --- | --- | --- |'))
    names = {'reinforce-minus-stage1/none': 'REINFORCE minus Stage 1 with no DFA',
             f'reinforce-minus-stage1/{EXECUTOR}': 'REINFORCE minus Stage 1 with Shared + executor',
             'dfa-minus-none/stage1-e6': 'DFA effect on Stage 1 E6',
             'dfa-minus-none/reinforce-e3': 'DFA effect on REINFORCE E3'}
    for key, change in contrasts.items():
        low, high = change['task_cluster_ci95_pp']
        text.append(f'| {names[key]} | {change["wins"]} | {change["losses"]} | '
                    f'{change["native_delta_pp"]:+.1f} | [{low:+.1f}, {high:+.1f}] |')
    return '\n'.join(text) + '\n'


def report(args):
    gate = assert_qualification(args.manifest, args.calibration)
    expected = {row['episode_id'] for row in suite_rows(read(args.manifest), 'evaluation')}
    conditions = {}
    for folder in args.execution:
        summary = read(folder/'summary.json')
        path = folder/'episodes.jsonl'
        if summary['manifest_sha256'] != sha(args.manifest) or summary['results_sha256'] != sha(path):
            raise ValueError('execution results differ from a frozen condition')
        key = (summary['system'], summary['policy'])
        if key in conditions:
            raise ValueError('duplicate execution condition')
        recorded = load_rows(path)
        if (summary['sources'] != source_hashes() or summary['simulator'] != gate['simulator']
                or summary['calibration_sha256'] != sha(args.calibration)
                or {row['episode_id'] for row in recorded} != expected):
            raise ValueError('condition simulator or scene coverage differs')
        conditions[key] = (summary, recorded)
    if set(conditions) != {(system, policy) for system in SYSTEMS for policy in POLICIES}:
        raise ValueError('require all four matched snapshot and policy conditions')
    for system in SYSTEMS:
        if len({conditions[system, p][0]['checkpoint_sha256'] for p in POLICIES}) != 1:
            raise ValueError('the same checkpoint must supply both policy conditions')
    scores = {f'{s}/{p}': m for (s, p), (m, _) in conditions.items()}
    contrasts = {f'reinforce-minus-stage1/{p}': paired(conditions[SYSTEMS[0], p][1], conditions[SYSTEMS[1], p][1])
                 for p in POLICIES}
    contrasts.update({f'dfa-minus-none/{s}': paired(conditions[s, 'none'][1], conditions[s, EXECUTOR][1])
                      for s in SYSTEMS})
    suite = read(args.manifest)['suite']
    freeze(args.output, {'suite': suite, 'conditions': scores, 'contrasts': contrasts})
    markdown = report_markdown(suite, scores, contrasts, gate)
    path = args.output.with_suffix('.md')
    if path.exists() and path.read_text(encoding='utf-8') != markdown:
        raise ValueError('existing human-readable report differs')
    path.write_text(markdown, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest='mode', required=True)
    prep = cli.add_parser('prepare')
    prep.add_argument('--suite', choices=SUITES, required=True)
    prep.add_argument('--libero-root', type=lambda v: Path(v).resolve(), required=True)
    prep.add_argument('--history', action='append', type=lambda v: Path(v).resolve(), required=True)
    for mode in ('calibrate', 'execute', 'report'):
        sub = cli.add_parser(mode)
        sub.add_argument('--manifest', type=Path, required=True)
        if mode != 'calibrate':
            sub.add_argument('--calibration', type=Path, required=True)
        if mode == 'execute':
            sub.add_argument('--predictions', type=Path, required=True)
        elif mode == 'report':
            sub.add_argument('--execution', action='append', type=Path, required=True)
    for sub in cli.choices.values():
        sub.add_argument('--output', type=lambda v: Path(v).resolve(), required=True)
    args = parser.parse_args()
    {'prepare': prepare, 'calibrate': play, 'execute': play, 'report': report}[args.mode](args)


if __name__ == '__main__':
    main()
