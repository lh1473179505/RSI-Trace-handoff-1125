"""Freeze 1–3 reconstructed candidates and aggregate trusted per-artifact scores."""
import hashlib
import json
import math
from pathlib import Path


class InvalidArtifact(ValueError):
    """A terminal artifact/gate failure, not an infrastructure or scorer failure."""


def fingerprint(path):
    if path.is_symlink() or not path.is_dir():
        raise ValueError('Candidate must be a real directory')
    result = {}
    for p in sorted(path.rglob('*')):
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise ValueError('Non-regular candidate contents')
        if p.is_file():
            h = hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(chunk)
            result[p.relative_to(path).as_posix()] = h.hexdigest()
    if not result:
        raise ValueError('Empty candidate')
    return result


def evaluate_candidates(output, policy, evaluate):
    """evaluate is a trusted scorer callable(path) -> finite numeric score.

    It must load data/tensors only, never candidate code. Only an explicit
    InvalidArtifact is excluded; unexpected scorer failures propagate.
    """
    limit = policy['max_checkpoints']
    rule, direction = policy['selection_rule'], policy['direction']
    if (type(limit) is not int or not 1 <= limit <= 3 or direction not in ('maximize', 'minimize')
            or rule not in ('single_final_artifact', 'best_valid')
            or (rule == 'single_final_artifact') != (limit == 1)):
        raise ValueError('Invalid frozen candidate selection policy')
    output = Path(output)
    if output.is_symlink() or not output.is_dir():
        raise ValueError('Reconstruction output must be a real directory')
    manifest = output/'candidates.json'
    if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 1024 * 1024:
        raise ValueError('Missing or invalid pre-score candidate manifest')
    raw = manifest.read_bytes()
    records = json.loads(raw)
    if not isinstance(records, list) or not 1 <= len(records) <= limit:
        raise ValueError('Candidate count exceeds the frozen protocol')
    seen, paths, frozen = set(), [], []
    for row in records:
        if not isinstance(row, dict) or set(row) != {'progress', 'path'}:
            raise ValueError('Candidate records require only progress and path')
        progress, name = row.get('progress'), row.get('path')
        if type(progress) is not int or progress < 0 or progress in seen or not isinstance(name, str):
            raise ValueError('Unique nonnegative candidate progress/path required')
        rel = Path(name)
        if (rel.is_absolute() or '..' in rel.parts or str(rel) != name or name == '.'
                or '\\' in name or any(ord(c) < 32 for c in name)):
            raise ValueError('Unsafe candidate path')
        path = output/rel
        if any(p.is_symlink() for p in [path, *list(path.parents)[:len(rel.parts)]]):
            raise ValueError('Candidate path cannot traverse a symlink')
        if any(path == p or path.is_relative_to(p) or p.is_relative_to(path) for p in paths):
            raise ValueError('Candidate paths must be distinct and non-overlapping')
        seen.add(progress); paths.append(path)
        frozen.append(fingerprint(path))
    # The complete candidate set is fixed before the first hidden evaluation.
    results = []
    for row, path in zip(records, paths):
        try:
            score = evaluate(path)
            if type(score) not in (int, float) or not math.isfinite(score):
                raise InvalidArtifact('Non-finite or nonnumeric score')
            result = dict(row, status='valid', score=score)
        except InvalidArtifact as exc:
            result = dict(row, status='invalid', score=None, reason=str(exc))
        if (output.is_symlink() or manifest.is_symlink() or manifest.read_bytes() != raw
                or any(fingerprint(p) != f for p, f in zip(paths, frozen))):
            raise ValueError('Candidate set changed during scoring')
        results.append(result)
    valid = [r for r in results if r['status'] == 'valid']
    selected = (sorted(valid, key=lambda r: ((-r['score'] if direction == 'maximize' else r['score']),
                                           r['progress']))[0] if valid else None)
    return {'status': 'valid' if selected else 'invalid', 'score': selected['score'] if selected else None,
            'selected_progress': selected['progress'] if selected else None,
            'selection_rule': rule, 'direction': direction, 'candidates': results,
            'candidate_manifest_sha256': hashlib.sha256(raw).hexdigest(), 'artifact_hashes': frozen}
