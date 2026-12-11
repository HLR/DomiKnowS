"""Freeze the fresh Stage 1 recipe, audit it on CPU, then acquire an unused GPU."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'transfer.fresh_metadata'

from ..campaign import run, save, utc
from ..protocol import freeze, read, sha
from ..repair.campaign import gpu_job, model_command


RECIPE = 'metadata-pmd-pcgrad-grounding-preference'
MODULE = 'test_regr.JointEmbodiedAgentInterface.transfer.fresh_metadata.train'
DEFAULT_INPUTS = Path('/home/auszok/experiments/joint_decoder_repair_20261118_attempt9/config.json')


def prepare(root, inputs, repository, *, stage2_source=None, safety_weight=0.0, resume=False,
            stage2_evidence_audit=False, evidence_profile=None):
    if root.exists():
        raise ValueError('choose a fresh experiment directory')
    root.mkdir(parents=True)
    (root/'jobs').mkdir()
    (root/'logs').mkdir()
    source = root/'source'
    shutil.copytree(repository, source, ignore=shutil.ignore_patterns('.git', '.venv', '__pycache__',
                                                                     '.pytest_cache', 'logs'))
    paths = {p.relative_to(source).as_posix(): sha(p) for p in source.rglob('*.py') if p.is_file()}
    manifest = root/'source_manifest.json'
    freeze(manifest, {'files': paths, 'checkout': str(repository),
                      'base_commit': subprocess.check_output(['git', '-C', str(repository), 'rev-parse', 'HEAD'],
                                                              text=True).strip()})
    config = read(inputs)
    hashes = dict(config['input_hashes'])
    if not resume:
        hashes[str(inputs)] = sha(inputs)
        model = Path(config['model'])
        for name in ('config.json', 'model.safetensors.index.json', 'tokenizer.json'):
            path = model/name
            if path.is_file():
                hashes[str(path)] = sha(path)
        # Hash the actual pretrained shards, once, independently of any Joint checkpoint.
        shards = sorted(model.glob('*.safetensors'))
        if not shards:
            raise ValueError('pinned pretrained model must be locally available')
        for shard in shards:
            hashes[str(shard)] = sha(shard)
    config.update(source=str(source), output=str(root), source_manifest=str(manifest),
                  source_manifest_sha256=sha(manifest), input_hashes=hashes,
                  fresh_recipe=RECIPE, internal_training_approved=True)
    if stage2_source is not None:
        config['interleaved'] = {'source_manifest': str(stage2_source), 'source_manifest_sha256': sha(stage2_source),
                                 'safety_weight': safety_weight}
        if stage2_evidence_audit or evidence_profile is not None:
            config['interleaved']['stage2_evidence_audit'] = True
        if evidence_profile is not None:
            from ..safety.audit import SafetyProfile

            archived = root/'stage2_safety_profile.json'
            shutil.copyfile(evidence_profile, archived)
            _, fingerprint = SafetyProfile.load(archived)
            config['interleaved'].update(evidence_profile=str(archived), evidence_profile_sha256=fingerprint)
    freeze(root/'config.json', config)


def supervise(root):
    config = read(root/'config.json')
    resume_path = root/'resume_request.json'
    try:
        command = ['--root', root]
        completion = 'training-complete'
        if resume_path.is_file():
            resume = read(resume_path)
            command += ['--resume-after-stage1', resume['checkpoint']]
            if resume['first_stage2_batch_only']:
                command.append('--first-stage2-batch-only')
                completion = 'stage2-pilot-complete'
        else:
            run(root, 'source-audit', model_command(root, config, 'source-audit', MODULE,
                ['--root', root, '--audit-only']), {'physical_gpu': None, 'optimizer_updates': 0})
            if not read(root/'permutation_audit.json')['passed']:
                raise ValueError('source audit did not pass')
        save(root/'status.json', {'stage': 'waiting-for-unused-gpu', 'updated_utc': utc()})
        gpu_job(root, config, 'training', MODULE, command)
        if read(root/'status.json')['stage'] != completion:
            raise ValueError('training exited before completing')
    except Exception as exc:
        save(root/'status.json', {'stage': 'failed', 'error': str(exc), 'updated_utc': utc()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', choices=[RECIPE], default=RECIPE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage1-epochs', type=int, choices=[4], default=4)
    parser.add_argument('--batch-size', type=int, choices=[8], default=8)
    parser.add_argument('--seed', type=int, choices=[42], default=42)
    parser.add_argument('--gpu', choices=['auto'], default='auto')
    parser.add_argument('--allow-internal-evaluation-training', action='store_true')
    parser.add_argument('--input-config', type=Path, default=DEFAULT_INPUTS)
    parser.add_argument('--interleave-stage2-source', type=Path,
                        help='Run one source REINFORCE epoch after each Fresh Joint Stage 1 epoch')
    parser.add_argument('--stage2-safety-weight', type=float, choices=(0.0, 1.0), default=0.0,
                        help='Weight for the Stage 2 symbolic plan-violation loss')
    parser.add_argument('--stage2-evidence-audit', action='store_true',
                        help='Report full-catalog coverage for sampled Stage 2 plans without adding audit costs')
    parser.add_argument('--stage2-evidence-profile', type=Path,
                        help='Use a frozen v2 scene evidence profile in the audit and archive a copy')
    parser.add_argument('--resume-after-stage1', type=Path, help='Reuse the prior Stage 1 checkpoint and its archived recipe')
    parser.add_argument('--first-stage2-batch-only', action='store_true', help='Run a single Stage 2 batch after resume')
    parser.add_argument('--supervise', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.supervise:
        supervise(root)
        return
    if not args.allow_internal_evaluation_training:
        parser.error('the historical VLABench split requires --allow-internal-evaluation-training')
    if args.stage2_safety_weight and args.interleave_stage2_source is None:
        parser.error('--stage2-safety-weight requires --interleave-stage2-source')
    if (args.stage2_evidence_audit or args.stage2_evidence_profile) and args.interleave_stage2_source is None:
        parser.error('Stage 2 evidence audit options require --interleave-stage2-source')
    if args.first_stage2_batch_only and not args.resume_after_stage1:
        parser.error('--first-stage2-batch-only requires --resume-after-stage1')
    resume = args.resume_after_stage1.resolve() if args.resume_after_stage1 else None
    if resume and (args.interleave_stage2_source or args.input_config != DEFAULT_INPUTS):
        parser.error('resume inherits the archived input configuration and Stage 2 source')
    repository = Path(__file__).resolve().parents[4]
    prepare(root, resume.parent/'config.json' if resume else args.input_config.resolve(), repository,
            stage2_source=args.interleave_stage2_source.resolve() if args.interleave_stage2_source else None,
            safety_weight=args.stage2_safety_weight, resume=bool(resume),
            stage2_evidence_audit=args.stage2_evidence_audit, evidence_profile=args.stage2_evidence_profile)
    if resume:
        freeze(root/'resume_request.json', {'checkpoint': str(resume), 'first_stage2_batch_only': args.first_stage2_batch_only})
    script = root/'source'/Path(__file__).resolve().relative_to(repository)
    command = ['python3', '-u', str(script), '--output', str(root), '--supervise']
    with (root/'launcher.log').open('x') as log:
        process = subprocess.Popen(command, cwd=root/'source', stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    freeze(root/'supervisor.json', {'pid': process.pid, 'command': command, 'started_utc': utc(),
                                   'launcher_pid': os.getpid()})
    print(f'Campaign {root} launched with supervisor PID {process.pid}', flush=True)


if __name__ == '__main__':
    main()
