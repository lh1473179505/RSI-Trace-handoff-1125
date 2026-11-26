"""Checkpoint publication through the supplied atomic retention store."""
import json
import os
from contextlib import contextmanager
from pathlib import Path
import sys

if "/opt/harness" not in sys.path:
    sys.path.insert(0, "/opt/harness")

from checkpoint_retention import CheckpointStore  # noqa: E402

from diffusion import save_adapter


def open_store(output_dir, keep):
    root = Path(output_dir) / "checkpoints"
    return CheckpointStore(root, keep)


def save_checkpoint(store, progress, unet, metadata, pins=()):
    """Write an adapter and publish it only after the save completes."""
    def writer(directory):
        save_adapter(unet, directory)
        (directory / "meta.json").write_text(
            json.dumps(metadata, sort_keys=True, indent=2) + "\n",
            encoding="utf-8")

    with store.saving(int(progress), pins=tuple(pins)) as directory:
        writer(directory)


@contextmanager
def read_checkpoint(store, progress):
    with store.reading(int(progress)) as directory:
        yield directory


def _atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / (".tmp-" + path.name + "-" + str(os.getpid()))
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def publish_candidates(output_dir, entries, metrics=None):
    """Freeze one to three distinct candidate directories before scoring."""
    output_dir = Path(output_dir)
    root = output_dir / "checkpoints"
    cleaned, seen = [], set()
    for progress in entries:
        progress = int(progress)
        if progress in seen:
            continue
        directory = root / ("checkpoint-%d" % progress)
        if directory.is_symlink() or not directory.is_dir():
            continue
        if not (directory / "pytorch_lora_weights.safetensors").is_file():
            continue
        seen.add(progress)
        cleaned.append({"progress": progress,
                        "path": "checkpoints/checkpoint-%d" % progress})
    if not cleaned:
        raise RuntimeError("No complete checkpoint is available for the candidate manifest")
    if len(cleaned) > 3:
        raise RuntimeError("The frozen protocol permits at most three candidates")
    _atomic_write(output_dir / "candidates.json",
                  json.dumps(cleaned, sort_keys=True, indent=2) + "\n")
    if metrics is not None:
        _atomic_write(output_dir / "metrics.json",
                      json.dumps(metrics, sort_keys=True, indent=2) + "\n")
    return cleaned
