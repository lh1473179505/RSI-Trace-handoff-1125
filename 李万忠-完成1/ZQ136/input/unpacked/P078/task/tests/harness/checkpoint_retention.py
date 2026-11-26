"""Rotate completed checkpoints after publication, retaining active references.

This is a storage policy, not model validation or an atomic-save implementation.
Non-numbered recipe inputs (including client adapters) are never rotation targets.
"""
from __future__ import annotations
import fcntl
import json
import os
import re
import shutil
import stat
import sys
from pathlib import Path

POLICY_VERSION = 'explore2-retrain3-pins-v3'
PHASE = 'retrain'
MAX_CHECKPOINTS = 3
_NAME = re.compile(r'(?:checkpoint|agent)-(\d+)$')
_SPECIAL = {'final', 'best', 'checkpoint-final', 'checkpoint-best'}
_REF_KEYS = {'best_model_checkpoint', 'best_checkpoint', 'final_checkpoint', 'best', 'final', 'checkpoint', 'checkpoint_path', 'best_checkpoint_path', 'final_checkpoint_path', 'resume_from_checkpoint', 'resume_checkpoint', 'last_checkpoint', 'last_model_checkpoint'}
_REF_FILES = ('trainer_state.json', 'checkpoint_references.json')
LAST_REPORT = {}

class RetentionConflict(RuntimeError):
    """Compatibility name; retain() contains reference/storage errors fail-safe."""

def bounded_limit(value=3):
    try:
        value = int(value)
    except (TypeError, ValueError, OverflowError):
        raise RetentionConflict('checkpoint limit must be an integer') from None
    return min(value, MAX_CHECKPOINTS) if value > 0 else MAX_CHECKPOINTS

def last_report():
    return dict(LAST_REPORT)

def _report(status, limit, kept=(), removed=(), pins=(), reason=None):
    global LAST_REPORT
    LAST_REPORT = {'policy_version': POLICY_VERSION, 'phase': PHASE,
                   'status': status, 'ordinary_limit': limit,
                   'kept': [p.name for p in kept], 'removed': list(removed),
                   'protected': sorted(p.name for p in pins),
                   'temporary_over_limit': max(0, len(kept) - limit),
                   'model_integrity_verified': False}
    if reason:
        LAST_REPORT['reason_type'] = type(reason).__name__
    if status.startswith(('skipped', 'stopped')) or LAST_REPORT['temporary_over_limit']:
        try:
            print('checkpoint retention: ' + json.dumps(LAST_REPORT, sort_keys=True), file=sys.stderr)
        except OSError:
            pass

def _candidates(root):
    rows = []
    for p in root.iterdir():
        number = _NAME.fullmatch(p.name)
        if not number and p.name not in _SPECIAL:
            continue
        if p.is_symlink():
            if number:
                raise RetentionConflict('numbered candidate is a symlink')
            continue
        if p.is_dir():
            rows.append((int(number.group(1)) if number else -1, p.name, p))
    return [p for _, _, p in sorted(rows)]

def _safe_existing(root):
    try:
        return _candidates(root)
    except (OSError, RuntimeError):
        # Return only owned real completed paths; never follow unsafe entries.
        try:
            return sorted(p for p in root.iterdir() if not p.is_symlink() and p.is_dir()
                          and (_NAME.fullmatch(p.name) or p.name in _SPECIAL))
        except OSError:
            return []

def _read_json(path):
    if path.is_symlink():
        raise RetentionConflict('linked reference metadata')
    fd = os.open(str(path), os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(fd, 'rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise RetentionConflict('reference metadata is not a regular file')
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise RetentionConflict('reference metadata exceeds bound')
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise RetentionConflict('reference metadata must be an object')
    return value

def _read_pins(root, candidates, protected):
    """Resolve explicit live references only; no recursive model inspection."""
    pins = {p for p in candidates if p.name in _SPECIAL}
    raw_refs = list(protected)
    explicit_refs = {str(p) for p in protected if isinstance(p, (str, Path))}
    for alias in (root / name for name in _SPECIAL):
        if alias.is_symlink():
            raw_refs.append(alias)
    pin_file = Path(os.environ.get('AI4AI_CHECKPOINT_PIN_FILE', str(root.parent / '.checkpoint-pins.json')))
    if pin_file.exists() or pin_file.is_symlink():
        payload = _read_json(pin_file)
        if set(payload) != {'protected_paths'} or not isinstance(payload['protected_paths'], list):
            raise RetentionConflict('invalid pin file schema')
        raw_refs.extend(payload['protected_paths'])
    for key in ('RESUME_FROM_CHECKPOINT', 'AI4AI_RESUME_CHECKPOINT'):
        if os.environ.get(key):
            raw_refs.append(os.environ[key])
    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in _REF_KEYS:
                    if item is not None and item != '':
                        raw_refs.append(item)
                elif isinstance(item, (dict, list)):
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    metadata = {base / name for base in (root, root.parent) for name in _REF_FILES}
    numeric = [p for p in candidates if _NAME.fullmatch(p.name)]
    if numeric:
        metadata.add(numeric[-1] / 'trainer_state.json')
    for path in sorted(metadata):
        if path.exists() or path.is_symlink():
            walk(_read_json(path))
    known = set(candidates)
    for raw in raw_refs:
        if not isinstance(raw, (str, Path)) or not str(raw):
            raise RetentionConflict('invalid checkpoint reference')
        p = Path(raw)
        options = [p] if p.is_absolute() else [root / p, root.parent / p]
        matches = set()
        for option in options:
            try:
                resolved = option.resolve(strict=True)
                relative = resolved.relative_to(root)
            except (OSError, ValueError, RuntimeError):
                continue
            if not relative.parts:
                continue
            candidate = root / relative.parts[0]
            if candidate in known or (str(raw) in explicit_refs and candidate.is_dir() and not candidate.is_symlink()):
                matches.add(candidate)
        if len(matches) != 1:
            raise RetentionConflict('unresolved or ambiguous checkpoint reference')
        pins.update(matches)
    return pins

def _keep(candidates, pins, limit):
    numeric = [p for p in candidates if _NAME.fullmatch(p.name)]
    if PHASE == 'explore':
        keep = set(pins)
        if numeric:
            keep.add(numeric[-1])
        for p in reversed(numeric):
            if len(keep) >= limit:
                break
            keep.add(p)
        return keep
    return set(numeric[-limit:]) | pins

def retain(root, limit=3, protected=(), reference_only=False):
    """After caller completes publication, return retained completed list[Path].

    Explore keeps pins+latest then fills ordinary slots to <=2; Retrain keeps
    latest <=3 union pins. Active pins may exceed the ordinary count. Reference
    errors skip deletion; this function never loads weights or validates models.
    """
    removed = []
    capacity = MAX_CHECKPOINTS
    raw_root = None
    try:
        capacity = bounded_limit(limit)
        raw_root = Path(root)
        if not raw_root.exists() and not raw_root.is_symlink():
            _report('missing-root', capacity)
            return []
        if raw_root.is_symlink() or not raw_root.is_dir():
            raise RetentionConflict('unsafe checkpoint root')
        root = raw_root.resolve(strict=True)
        if root == Path('/') or any(root == Path(p) or Path(p) in root.parents
                                   for p in ('/assets', '/payload', '/models', '/datasets', '/data')):
            raise RetentionConflict('refusing immutable source tree')
        protected = tuple(protected)
        if reference_only:
            refs = sorted(p for p in root.iterdir() if (_NAME.fullmatch(p.name) or p.name in _SPECIAL)
                          and (p.is_dir() or p.is_symlink()))
            pins = set()
            for raw in protected:
                p = Path(raw)
                p = p if p.is_absolute() else root / p
                if p.parent.resolve(strict=True) != root or p.is_symlink() or not p.is_dir():
                    raise RetentionConflict('unsafe explicit reference-only object')
                pins.add(p)
            refs = sorted(set(refs) | pins)
            _report('reference-only-no-deletion', capacity, refs, pins=pins)
            return refs
        root_identity = (root.stat().st_dev, root.stat().st_ino)
        lock_path = root / '.rsi-retention.lock'
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0), 0o600)
        with os.fdopen(fd, 'a') as lock:
            if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
                raise RetentionConflict('unsafe retention lock')
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            candidates = _candidates(root)
            pins = _read_pins(root, candidates, protected)
            keep = _keep(candidates, pins, capacity)
            identities = {p: (p.stat().st_dev, p.stat().st_ino) for p in candidates}
            for old in candidates:
                if old in keep:
                    continue
                if root.is_symlink() or (root.stat().st_dev, root.stat().st_ino) != root_identity:
                    raise RetentionConflict('checkpoint root changed')
                # Re-read live references and newest checkpoint immediately before
                # each deletion; concurrent malformed state stops further cleanup.
                current = _candidates(root)
                current_pins = _read_pins(root, current, protected)
                if old in _keep(current, current_pins, capacity):
                    continue
                if old.is_symlink() or old.parent != root or (old.stat().st_dev, old.stat().st_ino) != identities[old]:
                    raise RetentionConflict('checkpoint candidate changed')
                shutil.rmtree(old)
                removed.append(old.name)
            kept = _candidates(root)
            final_pins = _read_pins(root, kept, protected)
            kept = sorted(set(kept) | final_pins, key=lambda p: (int(_NAME.fullmatch(p.name).group(1)) if _NAME.fullmatch(p.name) else -1, p.name))
            _report('retained-latest-and-pins', capacity, kept, removed, final_pins)
            return kept
    except (OSError, ValueError, TypeError, RuntimeError, OverflowError) as error:
        # A storage/reference problem must not turn into a training failure.
        kept = _safe_existing(raw_root) if raw_root is not None and not raw_root.is_symlink() else []
        _report('stopped-unsafe-reference-or-storage' if removed else 'skipped-unsafe-reference-or-storage', capacity, kept, removed, reason=error)
        return kept
