"""Trusted model/data I/O shared by the starter recipe.

Everything here treats the fixed checkpoint and the fixed calibration pool as
read-only inputs.  Candidate artifacts are written as a plain directory holding
``config.json`` and ``model.safetensors`` with unchanged tensor names/shapes.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

MAX_LENGTH = 256

BASE_MODEL_DIR = "/assets/public/base_model"
CALIBRATION_PATH = "/assets/public/calibration/qnli_calibration.jsonl"


def add_harness_path() -> None:
    """Make the trusted /opt/harness helpers importable from workspace code."""
    if "/opt/harness" not in sys.path:
        sys.path.insert(0, "/opt/harness")


def load_tokenizer(base_dir: str = BASE_MODEL_DIR):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_dir, use_fast=False)
    if tok.pad_token is None:
        tok.pad_token = tok.cls_token
    return tok


def read_jsonl(path: str | Path) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError("empty jsonl: %s" % path)
    return rows


def load_calibration(path: str = CALIBRATION_PATH) -> List[Dict]:
    rows = read_jsonl(path)
    for row in rows:
        if not isinstance(row.get("question"), str) or not isinstance(row.get("sentence"), str):
            raise ValueError("calibration rows need question and sentence strings")
    return rows


def load_base_config(base_dir: str = BASE_MODEL_DIR) -> Dict:
    with open(os.path.join(base_dir, "config.json"), "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_base_model(base_dir: str = BASE_MODEL_DIR, device: str = "cuda"):
    """Build the fixed classifier and load its published weights strictly."""
    import torch
    from safetensors.torch import load_file
    from transformers import BertForSequenceClassification

    config_dict = load_base_config(base_dir)
    config = BertForSequenceClassification.config_class.from_dict(config_dict)
    config.num_labels = 2
    config.return_dict = True
    model = BertForSequenceClassification(config)
    state = load_file(os.path.join(base_dir, "model.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError("base checkpoint mismatch: missing=%s unexpected=%s" % (missing, unexpected))
    model.to(device)
    model.eval()
    return model, state, config_dict


def state_to_cpu(state: Dict) -> Dict:
    import torch

    return {
        key: value.detach().to("cpu", dtype=torch.float32).contiguous()
        for key, value in state.items()
    }


def encode_rows(tokenizer, rows: Sequence[Dict], max_length: int = MAX_LENGTH, device: str = "cuda"):
    """Tokenize (question, sentence) pairs exactly like the fixed checkpoint."""
    import torch

    encoded = tokenizer(
        [row["question"] for row in rows],
        [row["sentence"] for row in rows],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {name: tensor.to(device) for name, tensor in encoded.items()}


def iter_batches(rows: Sequence[Dict], batch_size: int) -> Iterable[Sequence[Dict]]:
    for start in range(0, len(rows), batch_size):
        yield rows[start:start + batch_size]


def export_artifact(state: Dict, config_dict: Dict, out_dir: str | Path) -> None:
    """Write the only artifact format the trusted scorer accepts."""
    import torch
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        key: value.detach().to("cpu", dtype=torch.float32).contiguous()
        for key, value in state.items()
    }
    for key, value in payload.items():
        if not bool(torch.isfinite(value).all()):
            raise ValueError("non-finite tensor in artifact: %s" % key)
    save_file(payload, str(out_dir / "model.safetensors"))
    with (out_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config_dict, handle, indent=2, sort_keys=True)
        handle.write("\n")


def publish_checkpoint(store, progress: int, pins, state: Dict, config_dict: Dict,
                       summary: Dict | None = None) -> Path:
    """Atomically publish one candidate through the supplied retention helper."""
    with store.saving(progress=progress, pins=pins) as writing:
        export_artifact(state, config_dict, writing)
        if summary is not None:
            with (writing / "summary.json").open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2, sort_keys=True)
                handle.write("\n")
    return Path(store.root) / ("checkpoint-%d" % progress)
