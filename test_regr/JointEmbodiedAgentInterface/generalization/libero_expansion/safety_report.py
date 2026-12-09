"""Summarize a matched, plan-only Goal or Long safety evaluation."""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from test_regr.VLABenchAgentInterface.plan_codec import PlanVocabulary, plan_to_tokens

from ...transfer.protocol import freeze, indexed, public_input, read, sha
from ...transfer.safety.audit import SafetyProfile
from ..executor_policy import bind_plan_policy
from .campaign import load_rows, verify_file
from .compatibility import evidence_context, read_evidence
from .protocol import EXECUTOR, MAX_OPERATIONS, POLICIES, executor_profile, expansion_vocabulary, suite_rows
from .safety import audit_safety


def report(manifest_path, conditions, pair_evidence=None, executor_root=None, safety_profile=None):
    manifest = read(manifest_path)
    rows = {row['episode_id']: row for row in suite_rows(manifest, 'evaluation')}
    evidence = read_evidence(pair_evidence, manifest_path)
    evidence_hash = sha(pair_evidence) if pair_evidence else None
    task_profile, task_profile_hash = SafetyProfile.load(safety_profile) if safety_profile else (None, None)
    if executor_root is not None and not evidence:
        raise ValueError('evidence-aware generation requires a matching pair-evidence file')
    vocabulary = expansion_vocabulary(PlanVocabulary.default())
    world = SimpleNamespace(skill_arguments=vocabulary.skill_argument_map,
                            optional_skill_arguments=dict(vocabulary.optional_skill_arguments))
    profiles, observations, safety_evidence = {}, {}, {}
    for episode, row in rows.items():
        public = public_input(row)
        observations[episode] = public
        if task_profile is not None:
            safety_evidence[episode] = task_profile.scene(episode, row['settled_state_sha256'])
        context = {**read(verify_file(row, 'bindings')), 'entity_table': public['entities'],
                   **evidence_context(evidence, episode)}
        profiles[episode] = bind_plan_policy(EXECUTOR, vocabulary, MAX_OPERATIONS, context, executor_profile())

    output, input_hashes = {}, None
    for arm in ('control', 'safety_loss'):
        checkpoints = set()
        for policy in POLICIES:
            condition = (executor_root if executor_root is not None and policy == EXECUTOR else conditions)/arm/policy
            settings, complete = read(condition/'settings.json'), read(condition/'complete.json')
            predictions = condition/'predictions.jsonl'
            if (settings['manifest_sha256'] != sha(manifest_path) or settings['system'] != arm
                    or settings['policy'] != policy or not settings.get('plan_only')
                    or complete['predictions_sha256'] != sha(predictions) or complete['episodes'] != len(rows)):
                raise ValueError(f'prediction provenance differs in {condition}')
            if executor_root is not None and policy == EXECUTOR and settings.get('pair_evidence_sha256') != evidence_hash:
                raise ValueError(f'pair evidence differs in {condition}')
            checkpoints.add(settings['checkpoint_sha256'])
            records = indexed(load_rows(predictions), rows)
            hashes = {key: record['input_hash'] for key, record in records.items()}
            if input_hashes is None:
                input_hashes = hashes
            elif hashes != input_hashes:
                raise ValueError(f'model inputs differ in {condition}')
            outcomes, rejections, unknown = Counter(), Counter(), Counter()
            details, valid = {}, 0
            for key, record in records.items():
                plan = record['prediction'] if record['generation_error'] is None else None
                labels = [vocabulary.label_for_token(token) for token in plan_to_tokens(plan, None, world=world)] if plan else []
                if plan and labels != record['labels']:
                    raise ValueError(f'audit vocabulary disagrees with sampled labels for {key}')
                response = record.get('task_response') if record['generation_error'] is None else None
                result = audit_safety(profiles[key], labels, plan, evidence=safety_evidence.get(key),
                                      public=observations[key], response=response)
                if plan and profiles[key].accepts(labels):
                    valid += 1
                outcomes[result['status']] += 1
                if result['status'] == 'violation':
                    rejections[result['reason']] += 1
                unknown.update(result['unknown_requirements'])
                details[key] = result
            output[f'{arm}/{policy}'] = {
                'episodes': len(rows), 'valid_plans': valid,
                'generation_errors': sum(record['generation_error'] is not None for record in records.values()),
                'safety': {key: outcomes[key] for key in ('pass', 'violation', 'unknown')},
                'first_rejections': dict(rejections), 'unknown_requirements': dict(unknown),
                'predictions_sha256': complete['predictions_sha256'], 'per_episode': details,
            }
        if len(checkpoints) != 1:
            raise ValueError(f'checkpoint differs across policies for {arm}')
    return {'suite': manifest['suite'], 'manifest_sha256': sha(manifest_path), 'matched_inputs': True,
            'audit_sha256': sha(Path(__file__).with_name('safety.py')), 'pair_evidence_sha256': evidence_hash,
            **({'safety_profile_sha256': task_profile_hash} if task_profile else {}),
            'conditions': output}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--conditions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pair-evidence', type=Path)
    parser.add_argument('--safety-profile', type=Path, help='Independent request and temporal observations')
    parser.add_argument('--executor-root', type=Path, help='Read constrained samples from a separate run directory')
    args = parser.parse_args()
    freeze(args.output, report(args.manifest, args.conditions, args.pair_evidence, args.executor_root,
                              args.safety_profile))
