"""Versioned source-patch publication and replay; stdlib plus Git, no task imports.

The verifier checks against its own baked baseline. Agent-side receipts are
identity claims, never approval. Read-only files are not a root-user sandbox.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import tempfile

VERSION = 1
MAX_BYTES = 1024 ** 3
MAX_FILES = 3000
BASELINE = Path('/opt/harness/baseline')
SUBMISSION = Path('/workspace/submission')
RUNTIME_METADATA_DIRS = {'.git', '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache'}
FORBIDDEN_DIRS = {'.git', '__pycache__', '.cache', '.venv', 'node_modules',
                  '.pytest_cache', '.mypy_cache', '.ruff_cache',
                  'checkpoints', 'datasets', 'outputs', 'logs'}
FORBIDDEN_SUFFIXES = {'.pyc', '.pyo', '.pt', '.pth', '.ckpt', '.safetensors', '.bin',
                      '.pkl', '.pickle', '.npy', '.npz', '.parquet', '.arrow',
                      '.csv', '.jsonl', '.png', '.jpg', '.jpeg', '.mp4', '.wav',
                      '.tar', '.gz', '.zip', '.so', '.whl'}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def relative(name):
    if not isinstance(name, str):
        raise ValueError('Source path must be a string')
    p = PurePosixPath(name)
    if (not name or p.is_absolute() or '..' in p.parts
            or '\\' in name or str(p) != name or any(ord(c) < 32 for c in name)):
        raise ValueError('Unsafe source path: ' + str(name))
    return p


def policy_check(policy):
    if not isinstance(policy, dict) or policy.get('schema_version') != VERSION:
        raise ValueError('Unsupported patch policy')
    paths = policy.get('editable_paths')
    if (not isinstance(paths, list) or not paths or any(not isinstance(p, str) for p in paths)
            or len(set(paths)) != len(paths)):
        raise ValueError('Explicit unique editable paths required')
    for name in paths:
        if name != '.':
            relative(name)
    return policy


def source_name(name):
    p = relative(name)
    if (set(p.parts) & FORBIDDEN_DIRS or p.suffix.lower() in FORBIDDEN_SUFFIXES
            or p.name in {'.gitattributes', '.gitmodules', '.gitconfig'}):
        raise ValueError('Source submission contains prohibited payload: ' + name)


def inventory(root, exclude=(), ignore_runtime_metadata=False):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('Expected a real source directory')
    rows, total = {}, 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        parent = Path(directory)
        dirs[:] = sorted(d for d in dirs if str((parent/d).relative_to(root)) not in exclude
                         and not (ignore_runtime_metadata and d in RUNTIME_METADATA_DIRS))
        for name in sorted(dirs + files):
            p = parent/name
            rel = p.relative_to(root).as_posix()
            if rel in exclude:
                continue
            if ignore_runtime_metadata and (name == '.git' or p.suffix.lower() in {'.pyc', '.pyo'}):
                continue
            mode = p.lstat().st_mode
            if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                raise ValueError('Non-regular source path: ' + rel)
            source_name(rel)
            if p.is_dir():
                continue
            total += p.stat().st_size
            if total > MAX_BYTES or len(rows) >= MAX_FILES:
                raise ValueError('Source exceeds 1 GiB / 3000 files')
            data = p.read_bytes()
            if b'\0' in data:
                raise ValueError('Binary payload in source: ' + rel)
            data.decode('utf-8')
            rows[rel] = [0o755 if mode & 0o111 else 0o644, digest(data)]
    return dict(sorted(rows.items()))


def identity(files, policy):
    return digest(canonical({'schema_version': VERSION, 'files': files, 'policy': policy}))


def copy_files(source, destination, files):
    destination.mkdir(parents=True, exist_ok=True)
    for name, (mode, _) in files.items():
        target = destination/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/name, target)
        target.chmod(mode)
    if inventory(destination) != files:
        raise ValueError('Source changed while copying')


def load_baseline(baseline):
    baseline = Path(baseline)
    if baseline.is_symlink() or not baseline.is_dir():
        raise ValueError('Missing immutable baseline')
    for name in ('identity.json', 'policy.json'):
        if (baseline/name).is_symlink() or not (baseline/name).is_file():
            raise ValueError('Invalid baseline metadata')
    policy = policy_check(json.loads((baseline/'policy.json').read_text()))
    files = inventory(baseline/'source')
    saved = json.loads((baseline/'identity.json').read_text())
    if saved != {'schema_version': VERSION, 'baseline_sha256': identity(files, policy), 'files': files}:
        raise ValueError('Baseline identity mismatch')
    return policy, files, saved['baseline_sha256']


def init(source, policy_path, destination):
    source, destination = Path(source), Path(destination)
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError('Baseline destination must be outside source')
    if destination.exists() or destination.is_symlink():
        raise ValueError('Baseline destination already exists')
    policy = policy_check(json.loads(Path(policy_path).read_text()))
    files = inventory(source)
    if not files:
        raise ValueError('Empty baseline')
    for name in policy['editable_paths']:
        if name != '.' and not any(p == name or p.startswith(name + '/') for p in files):
            raise ValueError('Editable scope absent from baseline: ' + name)
    # Fail the image build if its runtime cannot publish/replay a patch.
    subprocess.run(['git', '--version'], check=True, capture_output=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.baseline-', dir=destination.parent) as tmp:
        staged = Path(tmp)/'baseline'
        copy_files(source, staged/'source', files)
        (staged/'policy.json').write_bytes(canonical(policy))
        (staged/'identity.json').write_bytes(canonical({
            'schema_version': VERSION, 'baseline_sha256': identity(files, policy), 'files': files}))
        for p in staged.rglob('*'):
            p.chmod(0o555 if p.is_dir() or p.stat().st_mode & 0o111 else 0o444)
        staged.rename(destination)
    destination.chmod(0o555)
    return identity(files, policy)


@contextmanager
def repository(source, files):
    with tempfile.TemporaryDirectory(prefix='candidate-git-') as tmp:
        root = Path(tmp)
        work = root/'work'
        copy_files(source, work, files)
        env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
        env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_DIR=str(root/'git'), GIT_WORK_TREE=str(work), LC_ALL='C')
        def git(*args, input=None):
            result = subprocess.run(['git', '-c', 'core.hooksPath=' + os.devnull,
                                     '-c', 'core.attributesFile=' + os.devnull,
                                     '-c', 'core.autocrlf=false', '-c', 'core.filemode=true',
                                     *args], cwd=work, env=env, input=input,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            if result.returncode:
                raise ValueError('Git patch operation failed: ' + result.stderr.decode(errors='replace')[:2000])
            return result.stdout
        init_env = {k: v for k, v in env.items() if k not in ('GIT_DIR', 'GIT_WORK_TREE')}
        subprocess.run(['git', 'init', '--bare', str(root/'git')], env=init_env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=120)
        git('config', 'core.bare', 'false')
        git('add', '-A', '-f')
        tree = git('write-tree').decode().strip()
        yield work, git, tree


def changed_paths(before, after, policy):
    changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
    for name in changed:
        if not any(scope == '.' or name == scope or name.startswith(scope + '/')
                   for scope in policy['editable_paths']):
            raise ValueError('Change outside editable source scope: ' + name)
    return changed


def submit(workspace, baseline, destination, no_candidate=None):
    workspace, baseline, destination = (Path(p).absolute() for p in (workspace, baseline, destination))
    policy, original, baseline_id = load_baseline(baseline)
    if workspace.is_relative_to(destination):
        raise ValueError('Submission destination must not contain the workspace')
    if destination.exists() or destination.is_symlink():
        raise ValueError('Submission already exists; preserve the frozen candidate')
    excluded = ['.git']
    if destination.is_relative_to(workspace):
        excluded.append(destination.relative_to(workspace).as_posix())
    # The envelope is published after scanning, so temporary files cannot enter it.
    changed = []
    patch = b''
    if no_candidate is not None:
        if not isinstance(no_candidate, str) or not no_candidate.strip():
            raise ValueError('No-candidate needs a reason')
        kind = 'no_candidate'
    else:
        current = inventory(workspace, exclude=excluded, ignore_runtime_metadata=True)
        changed = changed_paths(original, current, policy)
        kind = 'candidate' if changed else 'baseline'
        with repository(baseline/'source', original) as (work, git, tree):
            shutil.rmtree(work)
            copy_files(workspace, work, current)
            git('add', '-A', '-f')
            patch = git('diff', '--cached', '--binary', '--full-index', '--no-ext-diff',
                        '--no-textconv', '--no-renames', tree, '--')
        if len(patch) > MAX_BYTES:
            raise ValueError('Patch exceeds 1 GiB')
    receipt = {'schema_version': VERSION, 'kind': kind, 'baseline_sha256': baseline_id,
               'patch_sha256': digest(patch), 'patch_bytes': len(patch),
               'changed_paths': changed if kind != 'no_candidate' else []}
    if no_candidate is not None:
        receipt['reason'] = no_candidate
    receipt_bytes = canonical(receipt)
    if len(receipt_bytes) > 1024 * 1024:
        raise ValueError('Submission receipt exceeds the verifier metadata bound')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.submission-', dir=destination.parent) as tmp:
        staged = Path(tmp)/'envelope'
        staged.mkdir()
        if kind != 'no_candidate':
            (staged/'candidate.patch').write_bytes(patch)
        (staged/'submission.json').write_bytes(receipt_bytes)
        staged.rename(destination)
    return receipt


def replay(submission, baseline, destination):
    submission, baseline, destination = map(Path, (submission, baseline, destination))
    policy, original, baseline_id = load_baseline(baseline)
    if submission.is_symlink() or not submission.is_dir():
        raise ValueError('Missing explicit submission')
    entries = list(submission.iterdir())
    if any(p.is_symlink() or not p.is_file() for p in entries):
        raise ValueError('Submission must contain regular envelope files only')
    meta = submission/'submission.json'
    if not meta.is_file() or meta.stat().st_size > 1024 * 1024:
        raise ValueError('Missing or oversized submission receipt')
    receipt = json.loads(meta.read_text())
    if receipt.get('schema_version') != VERSION or receipt.get('baseline_sha256') != baseline_id:
        raise ValueError('Submission does not match the verifier baseline')
    if receipt.get('kind') == 'no_candidate':
        raise ValueError('Agent explicitly submitted no candidate: ' + str(receipt.get('reason', ''))[:500])
    if {p.name for p in entries} != {'candidate.patch', 'submission.json'}:
        raise ValueError('Only candidate.patch and submission.json may cross phases')
    patch_path = submission/'candidate.patch'
    if patch_path.stat().st_size > MAX_BYTES:
        raise ValueError('Patch exceeds 1 GiB')
    patch = patch_path.read_bytes()
    if receipt.get('patch_sha256') != digest(patch) or receipt.get('patch_bytes') != len(patch):
        raise ValueError('Patch identity mismatch')
    if receipt.get('kind') != ('candidate' if patch else 'baseline'):
        raise ValueError('Empty patch requires explicit baseline submission')
    if destination.exists() or destination.is_symlink():
        raise ValueError('Replay destination must be new')
    with repository(baseline/'source', original) as (work, git, _):
        if patch:
            # Git rejects absolute paths/traversal and symlink traversal. Never
            # pass --unsafe-paths or run any candidate-provided Git configuration.
            git('apply', '--check', '--index', '-', input=patch)
            git('apply', '--index', '-', input=patch)
        resulting = inventory(work)
        changed = changed_paths(original, resulting, policy)
        if changed != receipt.get('changed_paths'):
            raise ValueError('Patch changed-path receipt mismatch')
        copy_files(work, destination, resulting)
    return dict(receipt, replay_source_sha256=identity(resulting, policy))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='mode', required=True)
    initp = commands.add_parser('init')
    initp.add_argument('--source', type=Path, required=True)
    initp.add_argument('--policy', type=Path, required=True)
    initp.add_argument('--destination', type=Path, default=BASELINE)
    submitp = commands.add_parser('submit')
    submitp.add_argument('--workspace', type=Path, default=Path('/workspace'))
    submitp.add_argument('--baseline', type=Path, default=BASELINE)
    submitp.add_argument('--destination', type=Path, default=SUBMISSION)
    submitp.add_argument('--no-candidate')
    args = p.parse_args(argv)
    result = (init(args.source, args.policy, args.destination) if args.mode == 'init'
              else submit(args.workspace, args.baseline, args.destination, args.no_candidate))
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
