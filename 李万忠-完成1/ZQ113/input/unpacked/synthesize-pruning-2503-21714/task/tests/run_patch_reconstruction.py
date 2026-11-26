"""Replay a verified source patch, then rebuild in the separate verifier."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import patch_submission
from run_reconstruction import (WORKSPACE, PUBLIC_ASSETS, OUTPUT, check_tree,
                                prepared_workspace, path_alias, run_command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=patch_submission.BASELINE)
    parser.add_argument('--public-assets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=int, required=True)
    parser.add_argument('--reserve-seconds', type=int)
    parser.add_argument('--receipt', type=Path, default=Path('/logs/verifier/patch-replay.json'))
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    reserve = args.reserve_seconds if args.reserve_seconds is not None else min(600, args.seconds // 10)
    if not command or not 0 < args.seconds <= 43200 or not 0 <= reserve < args.seconds:
        raise ValueError('Explicit bounded reconstruction command/budget required')
    if args.output.exists() or args.output.is_symlink() or args.receipt.exists() or args.receipt.is_symlink():
        raise ValueError('Reconstruction output and receipt must be new')
    check_tree(args.public_assets)
    assets, output = args.public_assets.resolve(), args.output.absolute()
    if any(p.is_relative_to(WORKSPACE.resolve()) for p in (assets, output.resolve())):
        raise ValueError('Assets and output must be outside the workspace')
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    proof = {'status': 'checking', 'schema_version': 1}
    try:
        with tempfile.TemporaryDirectory(prefix='patch-reconstruction-') as tmp:
            temporary = Path(tmp)
            source = temporary/'replayed'
            proof.update(patch_submission.replay(args.submission, args.baseline, source))
            proof['status'] = 'patch_verified'
            args.receipt.write_text(json.dumps(proof, sort_keys=True))
            import torch
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError('Exactly one CUDA GPU is required; no CPU fallback')
            for name in ('home', 'tmp'):
                (temporary/name).mkdir()
            env = dict(os.environ, HOME=str(temporary/'home'), TMPDIR=str(temporary/'tmp'),
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       MAX_WALL_TIME_SECONDS=str(args.seconds - reserve),
                       CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
            output.mkdir(parents=True)
            with prepared_workspace(source, WORKSPACE, temporary), \
                    path_alias(PUBLIC_ASSETS, assets), path_alias(OUTPUT, output):
                status = run_command(command, WORKSPACE, env, args.seconds)
            proof['exit_code'] = status
            if status:
                raise RuntimeError('Reconstruction failed: ' + str(status))
            check_tree(output)
            if not any(p.is_file() for p in output.rglob('*')):
                raise RuntimeError('Reconstruction produced no artifact')
            proof.update(status='reconstructed', exit_code=status)
    except BaseException as exc:
        proof.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:2000])
        raise
    finally:
        args.receipt.write_text(json.dumps(proof, sort_keys=True))


if __name__ == '__main__':
    main()
