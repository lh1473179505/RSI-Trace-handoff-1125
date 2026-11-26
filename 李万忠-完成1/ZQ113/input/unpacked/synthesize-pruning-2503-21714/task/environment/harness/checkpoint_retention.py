"""Atomic checkpoint publication with explicit pins and reader references.

All writers/readers of this checkpoint store must use this API. It is not an
interceptor for arbitrary third-party saves; integrate it at the actual save path.
"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import uuid


class CheckpointStore:
    def __init__(self, root, keep):
        if type(keep) is not int or not 1 <= keep <= 3:
            raise ValueError('Checkpoint retention must be 1–3')
        self.root, self.keep = Path(root), keep
        if self.root.is_symlink():
            raise ValueError('Checkpoint store cannot be a symlink')
        self.root.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _locked(self):
        if any((self.root/name).is_symlink() for name in ('.retention.lock', '.retention.json')):
            raise ValueError('Checkpoint state must not be a symlink')
        with (self.root/'.retention.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.root/'.retention.json'
            state = json.loads(path.read_text()) if path.exists() else {'entries': {}, 'pins': {}}
            yield state
            self._persist(state)

    def _persist(self, state):
        tmp = self.root/('.retention-' + uuid.uuid4().hex)
        try:
            with tmp.open('w') as f:
                json.dump(state, f, sort_keys=True)
                f.flush(); os.fsync(f.fileno())
            tmp.replace(self.root/'.retention.json')
            fd = os.open(self.root, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)

    def _prune(self, state, protect=()):
        pinned = set(state['pins'].values()) | set(protect)
        entries = state['entries']
        if entries:
            pinned.add(max(entries, key=lambda n: entries[n]['progress']))
        for name in sorted(list(entries), key=lambda n: entries[n]['progress']):
            if len(entries) <= self.keep:
                break
            if name in pinned or entries[name]['readers']:
                continue
            target = self.root/name
            if target.is_symlink() or not target.is_dir():
                raise ValueError('Checkpoint inventory changed outside store: ' + name)
            del entries[name]
            # Persist removal before deleting bytes: an interrupted cleanup may
            # leave an orphan directory, never a live reference to deleted data.
            self._persist(state)
            shutil.rmtree(target)
        state['temporary_excess'] = max(0, len(entries) - self.keep)
        state['protected'] = sorted(pinned | {n for n, e in entries.items() if e['readers']})

    @contextmanager
    def saving(self, progress, pins=()):
        """Write to the yielded directory; publish only after successful exit.

        pins may contain best/final/resume or a caller-owned named reference.
        Moving a pin to this checkpoint releases its previous target atomically.
        """
        if type(progress) is not int or progress < 0:
            raise ValueError('Progress must be a nonnegative integer')
        if any(not isinstance(p, str) or not p for p in pins):
            raise ValueError('Pins must be explicit reference names')
        name = 'checkpoint-' + str(progress)
        writing = self.root/('.writing-' + uuid.uuid4().hex)
        writing.mkdir()
        try:
            yield writing
            files = list(writing.rglob('*'))
            if (not any(p.is_file() for p in files) or any(
                    not (stat.S_ISREG(p.lstat().st_mode) or stat.S_ISDIR(p.lstat().st_mode)) for p in files)):
                raise ValueError('Checkpoint must contain completed regular files')
            for p in files:
                if p.is_file():
                    with p.open('rb') as f:
                        os.fsync(f.fileno())
            with self._locked() as state:
                if name in state['entries'] or (self.root/name).exists():
                    raise ValueError('Checkpoint progress already published')
                writing.rename(self.root/name)
                state['entries'][name] = {'progress': progress, 'readers': []}
                state['pins'].update({pin: name for pin in pins})
                self._persist(state)
                self._prune(state, protect=(name,))
        finally:
            if writing.exists():
                shutil.rmtree(writing)

    def pin(self, reference, progress=None):
        if not isinstance(reference, str) or not reference:
            raise ValueError('Named reference required')
        with self._locked() as state:
            if progress is None:
                state['pins'].pop(reference, None)
            else:
                name = 'checkpoint-' + str(progress)
                if name not in state['entries']:
                    raise ValueError('Cannot pin an unpublished checkpoint')
                state['pins'][reference] = name
            self._prune(state)

    @contextmanager
    def reading(self, progress):
        name, token = 'checkpoint-' + str(progress), uuid.uuid4().hex
        with self._locked() as state:
            if name not in state['entries']:
                raise ValueError('Cannot read an unpublished checkpoint')
            state['entries'][name]['readers'].append(token)
        try:
            yield self.root/name
        finally:
            with self._locked() as state:
                state['entries'][name]['readers'].remove(token)
                self._prune(state)


# A crashed reader's reference is intentionally retained. Recovery must establish
# that the reader is gone before clearing it; age alone is not release evidence.
