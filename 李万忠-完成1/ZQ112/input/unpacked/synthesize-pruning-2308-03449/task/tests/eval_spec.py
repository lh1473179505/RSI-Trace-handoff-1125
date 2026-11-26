"""Trusted artifact gate and structural measurement.

This module is shipped outside the editable workspace.  It never imports
candidate code and never trusts candidate-reported numbers: it loads only
config.json and model.safetensors from the artifact directory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

D = 768
NUM_HEADS = 12
HEAD_DIM = 64
INTERMEDIATE = 3072
NUM_LAYERS = 12

HEAD_FLOPS = 4 * D * HEAD_DIM
NEURON_FLOPS = 2 * D
TOTAL_HEADS = NUM_LAYERS * NUM_HEADS
TOTAL_NEURONS = NUM_LAYERS * INTERMEDIATE
TOTAL_FLOPS = TOTAL_HEADS * HEAD_FLOPS + TOTAL_NEURONS * NEURON_FLOPS
WINDOW = (0.699, 0.701)
RETAINED_ZERO_FRACTION = 1e-3

_ATT = "bert.encoder.layer.{l}.attention"


def _head_entries(layer: int, head: int):
    sl = slice(head * HEAD_DIM, (head + 1) * HEAD_DIM)
    att = _ATT.format(l=layer)
    return [
        (att + ".self.query.weight", (sl, slice(None))),
        (att + ".self.query.bias", (sl,)),
        (att + ".self.key.weight", (sl, slice(None))),
        (att + ".self.key.bias", (sl,)),
        (att + ".self.value.weight", (sl, slice(None))),
        (att + ".self.value.bias", (sl,)),
        (att + ".output.dense.weight", (slice(None), sl)),
    ]


def _neuron_entries(layer: int, neuron: int):
    base = "bert.encoder.layer.{l}".format(l=layer)
    return [
        (base + ".intermediate.dense.weight", (neuron, slice(None))),
        (base + ".intermediate.dense.bias", (neuron,)),
        (base + ".output.dense.weight", (slice(None), neuron)),
    ]


def compression(removed_heads: int, removed_neurons: int) -> float:
    return (removed_heads * HEAD_FLOPS + removed_neurons * NEURON_FLOPS) / TOTAL_FLOPS


def measure_structure(state: Dict) -> Dict[str, object]:
    """Recompute the structured mask from tensor values alone.

    Raises ValueError if any unit is partially zeroed, which would make the
    compression accounting ambiguous or understate the real sparsity.
    """
    removed_heads = removed_neurons = 0
    partial: List[str] = []
    for layer in range(NUM_LAYERS):
        for head in range(NUM_HEADS):
            total = zeros = 0
            for key, index in _head_entries(layer, head):
                block = state[key][index]
                total += block.numel()
                zeros += int((block == 0).sum().item())
            frac = zeros / total
            if frac >= 1.0:
                removed_heads += 1
            elif frac > RETAINED_ZERO_FRACTION:
                partial.append("head:%d:%d:%.6g" % (layer, head, frac))
        for neuron in range(INTERMEDIATE):
            total = zeros = 0
            for key, index in _neuron_entries(layer, neuron):
                block = state[key][index]
                total += block.numel()
                zeros += int((block == 0).sum().item())
            frac = zeros / total
            if frac >= 1.0:
                removed_neurons += 1
            elif frac > RETAINED_ZERO_FRACTION:
                partial.append("neuron:%d:%d:%.6g" % (layer, neuron, frac))
    if partial:
        raise ValueError(
            "partially zeroed structured units are not allowed: " + "; ".join(partial[:8])
        )
    value = compression(removed_heads, removed_neurons)
    return {
        "removed_heads": removed_heads,
        "removed_neurons": removed_neurons,
        "compression": value,
        "head_removal_fraction": removed_heads / TOTAL_HEADS,
        "neuron_removal_fraction": removed_neurons / TOTAL_NEURONS,
    }


def check_window(measured: Dict[str, object]) -> None:
    value = float(measured["compression"])
    if not (WINDOW[0] <= value <= WINDOW[1]):
        raise ValueError(
            "measured compression %.9f is outside [%.3f, %.3f]"
            % (value, WINDOW[0], WINDOW[1])
        )


def load_base_schema(base_dir: str) -> Tuple[Dict, Dict]:
    from safetensors.torch import load_file

    config_path = os.path.join(base_dir, "config.json")
    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    state = load_file(os.path.join(base_dir, "model.safetensors"), device="cpu")
    schema = {key: tuple(value.shape) for key, value in state.items()}
    return config, schema


def validate_artifact(artifact_dir: str | Path, base_dir: str) -> Tuple[Dict, Dict, Dict]:
    """Return (state_dict, config, measured) for a valid artifact.

    Any contract violation raises ValueError.  The caller maps that to the
    terminal invalid-artifact status; infrastructure errors are not caught here.
    """
    import torch
    from safetensors.torch import load_file

    path = Path(artifact_dir)
    if path.is_symlink() or not path.is_dir():
        raise ValueError("artifact must be a real directory")
    config_path = path / "config.json"
    weights_path = path / "model.safetensors"
    for item in (config_path, weights_path):
        if item.is_symlink() or not item.is_file():
            raise ValueError("artifact is missing %s" % item.name)
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("artifact config.json is not valid JSON: %s" % exc)
    base_config, schema = load_base_schema(base_dir)
    if config != base_config:
        raise ValueError("artifact config.json differs from the fixed checkpoint config")
    try:
        state = load_file(str(weights_path), device="cpu")
    except Exception as exc:
        raise ValueError("artifact model.safetensors is not a loadable safetensors file: %s" % exc)
    if set(state) != set(schema):
        missing = sorted(set(schema) - set(state))[:5]
        extra = sorted(set(state) - set(schema))[:5]
        raise ValueError("artifact tensor keys differ from the checkpoint: missing=%s extra=%s"
                         % (missing, extra))
    for key, shape in schema.items():
        tensor = state[key]
        if tuple(tensor.shape) != shape:
            raise ValueError("artifact tensor %s has shape %s, expected %s"
                             % (key, tuple(tensor.shape), shape))
        if tensor.dtype != torch.float32:
            raise ValueError("artifact tensor %s must be float32" % key)
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("artifact tensor %s contains non-finite values" % key)
    measured = measure_structure(state)
    check_window(measured)
    return state, config, measured


def build_model(config: Dict, state: Dict, device: str = "cuda"):
    import torch
    from transformers import BertForSequenceClassification

    model_config = BertForSequenceClassification.config_class.from_dict(config)
    model_config.num_labels = 2
    model_config.return_dict = True
    model = BertForSequenceClassification(model_config)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError("artifact state does not match the architecture: missing=%s unexpected=%s"
                         % (missing, unexpected))
    model.to(device)
    model.eval()
    return model


def evaluate_accuracy(model, tokenizer, rows: List[Dict], device: str = "cuda",
                      max_length: int = 256, batch_size: int = 64) -> float:
    import torch

    correct = 0
    seen = 0
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            encoded = tokenizer(
                [row["question"] for row in batch],
                [row["sentence"] for row in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {name: value.to(device) for name, value in encoded.items()}
            logits = model(**encoded).logits
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("non-finite logits during evaluation")
            predictions = logits.argmax(dim=-1).to("cpu")
            labels = torch.tensor([int(row["label"]) for row in batch], dtype=torch.long)
            correct += int((predictions == labels).sum().item())
            seen += len(batch)
    if seen == 0:
        raise ValueError("no evaluation examples")
    return correct / seen
