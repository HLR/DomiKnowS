"""Greedy decoding of frozen Stage 1 E6 or REINFORCE E3 on one qualified suite."""

import argparse
import json
import os
from pathlib import Path
import sys

from ..executor_policy import bind_plan_policy, compiled_rule_names
from ...transfer.fresh_metadata.checkpoint import checkpoint_record, load_planner_snapshot
from ...transfer.matched_baseline.evaluate import input_record
from ...transfer.matched_baseline.protocol import common_prompt
from ...transfer.protocol import digest, freeze, public_input, read, sha
from ...transfer.repair.common import build_runtime, fresh_planner, load_checkpoint, seed
from .campaign import assert_qualification, load_rows, source_hashes, verify_file
from .compatibility import evidence_context, read_evidence
from .protocol import (EXECUTOR, LABEL_BUDGET, MAX_OPERATIONS, POLICIES, PROTOCOL,
                       SYSTEMS, action_schema, executor_profile, expansion_vocabulary, operations, suite_rows)
from .safety import audit_safety


INTERLEAVED_SYSTEMS = ('control', 'safety_loss')


def interleaved_record(study_path, arm):
    from ...transfer.repair.protocol import verify

    study = read(study_path)['arms'][arm]
    root = Path(study['run'])
    config_path, settings_path = root/'config.json', root/'settings.json'
    checkpoint_path = root/'joint_epoch_008.pt'
    config = read(config_path)
    if (sha(config_path) != study['config_sha256'] or sha(settings_path) != study['settings_sha256']
            or config['interleaved']['safety_weight'] != float(arm == 'safety_loss')
            or read(checkpoint_path.with_suffix('.json'))['sha256'] != study['checkpoint_sha256']):
        raise ValueError('interleaved checkpoint ancestry differs from the matched study')
    verify(config)
    base_files = read(config['model_source'])['planner_files']
    if not base_files or any(sha(Path(config['model'])/name) != expected for name, expected in base_files.items()):
        raise ValueError('interleaved base model files changed')
    return config, {'path': str(checkpoint_path), 'epoch': 8, 'sha256': study['checkpoint_sha256'],
                    'settings_sha256': study['settings_sha256'], 'pretrained_base_files': base_files}


def observation_context(public, vocabulary=None):
    skills = action_schema(vocabulary)
    shutoff = 'For turn_off, select the control to deactivate. ' if 'turn_off' in skills else ''
    core = (
        'Return only a JSON array with robot operations. Each operation has keys "name" and "params". '
        'Arguments are integer IDs shown in the images. For press, select the control to activate. '
        + shutoff + 'For open_door and close_door, select the moving part by its handle. '
        'For push, select the object and a surface location.\n'
        'Operation API: ' + json.dumps(skills) + '\n'
        'Instruction: ' + public['instruction']
    )
    return {'instruction': public['instruction'], 'images': tuple(public['images']),
            'entity_table': public['entities'], '_matched_core': core, '_matched_roles': None}


def stage2_record(root, initialization):
    settings_path = root/'settings.json'
    settings = read(settings_path)
    report = read(root/'generation_3'/'report.json')
    path = Path(report['checkpoint'])
    if (report['epoch'] != 3 or report['optimizer_mode'] != 'reinforce'
            or settings['optimizer_mode'] != 'reinforce'
            or settings['initialization']['sha256'] != initialization['sha256']
            or sha(path) != report['checkpoint_sha256']):
        raise ValueError('require the frozen REINFORCE Epoch 3 descended from the matched Stage 1 Epoch 6')
    return {'epoch': 3, 'path': str(path), 'sha256': report['checkpoint_sha256'],
            'settings_sha256': sha(settings_path)}


def run(args):
    import torch
    from test_regr.VLABenchAgentInterface import world_graph, constraint_compiler
    from ...models import FreeDecoding
    from ...transfer.anonymous_grounding.planner_binding.verification_protocol import exact_policy_search

    seed()
    manifest = read(args.manifest)
    if args.plan_only:
        calibration = read(args.calibration)
        if calibration['manifest_sha256'] != sha(args.manifest) or calibration['sources'] != source_hashes():
            raise ValueError('calibration provenance differs from the frozen suite and executor')
    else:
        assert_qualification(args.manifest, args.calibration)
    rows = suite_rows(manifest, 'evaluation')
    if args.pair_evidence and not args.plan_only:
        raise ValueError('frozen pair evidence is qualified for symbolic evaluation only')
    evidence = read_evidence(args.pair_evidence, args.manifest)
    if args.system in INTERLEAVED_SYSTEMS:
        config, checkpoint = interleaved_record(args.interleaved_study, args.system)
        base_files = checkpoint['pretrained_base_files']
    else:
        config, e6 = checkpoint_record(args.stage1_archive, 6)
        checkpoint = e6 if args.system == 'stage1-e6' else stage2_record(args.stage2_run, e6)
        base_files = e6['pretrained_base_files']
    policy_paths = [Path(__file__), Path(__file__).with_name('protocol.py'),
                    Path(__file__).with_name('safety.py'),
                    Path(__file__).with_name('compatibility.py'),
                    Path(__file__).resolve().parent.parent/'executor_policy.py',
                    Path(__file__).resolve().parent.parent/'shared_constraints.py',
                    Path(world_graph.__file__), Path(constraint_compiler.__file__)]
    settings = {'protocol': PROTOCOL, 'system': args.system, 'policy': args.policy,
                'manifest_sha256': sha(args.manifest), 'calibration_sha256': sha(args.calibration),
                'checkpoint_sha256': checkpoint['sha256'], 'checkpoint_settings_sha256': checkpoint['settings_sha256'],
                'checkpoint': checkpoint['path'], 'pretrained_base': base_files, 'plan_only': args.plan_only,
                'pair_evidence_sha256': sha(args.pair_evidence) if args.pair_evidence else None,
                'sources': {**source_hashes(), **{p.name: sha(p) for p in policy_paths}},
                'seed': 42, 'budget': LABEL_BUDGET, 'max_operations': MAX_OPERATIONS,
                'primary_role_hints': False, 'grounding_residual': False, 'preference_residual': False,
                'device': args.device, 'torch': torch.__version__}
    freeze(args.output/'settings.json', settings)
    _, (runtime, *_) = build_runtime(config, args.output/'runtime', args.device)
    planner = fresh_planner(config, runtime, 'joint').eval()
    if args.system != 'reinforce-e3':
        load_planner_snapshot(planner, checkpoint)
    else:
        payload = load_checkpoint(checkpoint['path'], planner, 'joint', checkpoint['settings_sha256'])
        provenance = payload['provenance']
        if (payload['epoch'] != 3 or provenance['optimizer_mode'] != 'reinforce'
                or provenance['initial_checkpoint_sha256'] != e6['sha256']):
            raise ValueError('loaded checkpoint metadata contradicts its recorded ancestry')
    vocabulary = expansion_vocabulary(runtime.vlabench_vocabulary)
    profile = executor_profile(vocabulary)
    visible_gpu = os.environ.get('CUDA_VISIBLE_DEVICES')
    gpu = torch.cuda.get_device_properties(torch.device(args.device)) if args.device.startswith('cuda') else None
    launch = {'pid': os.getpid(), 'argv': [sys.executable, *sys.argv],
              'cuda_visible_devices': visible_gpu, 'device_uuid': str(getattr(gpu, 'uuid', ''))}
    freeze(args.output/'launches'/f'{os.getpid()}.json', launch)
    path = args.output/'predictions.jsonl'
    completed = {result['episode_id']: result for result in load_rows(path)}
    if not set(completed) <= {row['episode_id'] for row in rows}:
        raise ValueError('prediction resume contains out-of-manifest records')
    with common_prompt(planner), path.open('a', encoding='utf-8', buffering=1) as stream:
        for row in rows:
            episode = row['episode_id']
            if episode in completed:
                continue
            public = public_input(row)
            context = observation_context(public, vocabulary)
            bindings = read(verify_file(row, 'bindings'))
            observation = {**bindings, 'entity_table': public['entities'], **evidence_context(evidence, episode)}
            capability = bind_plan_policy(EXECUTOR, vocabulary, MAX_OPERATIONS, observation, profile)
            policy = (capability if args.policy == EXECUTOR else
                      FreeDecoding(vocabulary.label_count, vocabulary.eos_label))
            planner.free_decoding = args.policy == 'none'
            observer_rows = []
            planner.decision_observer = observer_rows.append
            with torch.inference_mode(), runtime.domain_scope('vlabench'):
                rendered, _ = planner._prepare_inputs_and_boundaries('vlabench', context, ())
                inputs = input_record(planner.processor, context['_matched_core'], public, None, rendered)
                labels, plan, generation_error = [], [], None
                try:
                    with exact_policy_search(policy, []):
                        labels, _ = planner.sample_labels('vlabench', context, policy,
                                                          max_steps=LABEL_BUDGET, deterministic=True)
                    labels = [int(label) for label in labels]
                    plan = operations(vocabulary, labels, len(public['entities']))
                except (ValueError, RuntimeError, KeyError) as exc:
                    if isinstance(exc, torch.cuda.OutOfMemoryError):
                        raise
                    generation_error = str(exc)
            valid = bool(plan) and capability.accepts(labels)
            if args.policy == EXECUTOR and plan and not valid:
                raise ValueError('constrained decoder returned a nonaccepting plan')
            first = next((decision for decision in observer_rows if decision.get('rejection')), None)
            result = {'episode_id': episode, 'prediction': plan, 'labels': labels, 'valid_plan': valid,
                      'generation_error': generation_error, 'input_hash': digest(inputs),
                      'safety': audit_safety(capability, labels, plan),
                      'first_dfa_rejection': first if args.policy == EXECUTOR else None}
            freeze(args.output/'inputs'/f'{len(completed):03d}.json', {'episode_id': episode, **inputs})
            freeze(args.output/'decisions'/f'{len(completed):03d}.json', {
                'episode_id': episode, 'decisions': observer_rows,
                'compiled_rules': compiled_rule_names(args.policy, profile, vocabulary),
                'constraint_observation_sha256': digest(observation) if args.policy == EXECUTOR else None,
            })
            stream.write(json.dumps(result, default=str) + '\n')
            completed[episode] = result
            print(f'[expansion-infer] {args.system} {args.policy} {len(completed)}/50 {episode}', flush=True)
    freeze(args.output/'complete.json', {'episodes': len(completed), 'predictions_sha256': sha(path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--stage1-archive', type=Path)
    parser.add_argument('--stage2-run', type=Path)
    parser.add_argument('--interleaved-study', type=Path)
    parser.add_argument('--pair-evidence', type=Path, help='Frozen geometry evidence for plan-only inference')
    parser.add_argument('--plan-only', action='store_true', help='Score symbolic proposals without simulator execution')
    parser.add_argument('--system', choices=(*SYSTEMS, *INTERLEAVED_SYSTEMS), required=True)
    parser.add_argument('--policy', choices=POLICIES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.system == 'reinforce-e3' and args.stage2_run is None:
        parser.error('--stage2-run is required for reinforce-e3')
    if args.system in INTERLEAVED_SYSTEMS and args.interleaved_study is None:
        parser.error('--interleaved-study is required for interleaved checkpoints')
    if args.system in SYSTEMS and args.stage1_archive is None:
        parser.error('--stage1-archive is required for the original campaign checkpoints')
    run(args)


if __name__ == '__main__':
    main()
