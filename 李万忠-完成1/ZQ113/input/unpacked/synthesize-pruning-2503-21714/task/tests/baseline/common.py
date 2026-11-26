"""Shared helpers for the fixed dense start and pruning recipes.

Everything here is ordinary infrastructure: model/data loading, the frozen
reference pruning rule, inference, and metric helpers.  It is deliberately not a
research recipe; a candidate may rewrite any part of the editable workspace.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer, BertForSequenceClassification

DENSE_DIR = Path(os.environ.get("DENSE_DIR", "/assets/public/dense"))
TRAIN_JSONL = Path(os.environ.get("TRAIN_JSONL", "/assets/public/data/train.jsonl"))
DEV_JSONL = Path(os.environ.get("DEV_JSONL", "/assets/public/data/dev.jsonl"))
MAX_LENGTH = 128

# The frozen eligible-parameter set: the six weight matrices of every encoder
# layer.  Embeddings, biases, LayerNorm parameters, the pooler and the
# classification head are never eligible for pruning.
_ELIGIBLE = re.compile(
    r"^bert\.encoder\.layer\.\d+\."
    r"(?:attention\.self\.(?:query|key|value)\.weight"
    r"|attention\.output\.dense\.weight"
    r"|intermediate\.dense\.weight"
    r"|output\.dense\.weight)$"
)


def eligible_keys(state_dict) -> list[str]:
    return sorted(k for k in state_dict if _ELIGIBLE.match(k))


def load_dense_state(dense_dir: Path | str = DENSE_DIR) -> dict[str, torch.Tensor]:
    path = Path(dense_dir) / "model.safetensors"
    state = load_file(str(path))
    return {k: v.to(torch.float32) if v.is_floating_point() else v for k, v in state.items()}


def save_state(state: dict[str, torch.Tensor], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {}
    for key, value in state.items():
        value = value.detach().cpu()
        if value.is_floating_point():
            value = value.to(torch.float32)
        clean[key] = value.contiguous()
    save_file(clean, str(path))


def load_jsonl(path: Path | str) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_model(dense_dir: Path | str = DENSE_DIR) -> BertForSequenceClassification:
    config = AutoConfig.from_pretrained(str(dense_dir), local_files_only=True)
    return BertForSequenceClassification(config)


def build_tokenizer(dense_dir: Path | str = DENSE_DIR):
    return AutoTokenizer.from_pretrained(str(dense_dir), local_files_only=True)


def load_model_with_state(dense_dir, state, device="cuda"):
    model = build_model(dense_dir)
    model.load_state_dict(state, strict=True)
    return model.to(device)


def magnitude_prune(state: dict[str, torch.Tensor], ratio: float = 0.70) -> dict[str, torch.Tensor]:
    """Frozen ordinary reference rule: per-eligible-tensor magnitude pruning.

    For every eligible tensor the ``int(numel * ratio)`` smallest-magnitude
    entries are set to zero.  Ties are broken by flat index (stable sort), so
    the result is deterministic.  The same rule is implemented independently in
    the trusted scorer.
    """
    if not 0.0 <= ratio < 1.0:
        raise ValueError("ratio must be in [0, 1)")
    out = {k: v.clone() for k, v in state.items()}
    for key in eligible_keys(out):
        weight = out[key].to(torch.float32)
        flat = weight.reshape(-1)
        keep_count = flat.numel() - int(flat.numel() * ratio)
        order = torch.argsort(flat.abs(), stable=True)
        drop = order[: flat.numel() - keep_count]
        flat[drop] = 0
        out[key] = flat.reshape(weight.shape)
    return out


def eligible_sparsity(state: dict[str, torch.Tensor]) -> float:
    zeros = 0
    total = 0
    for key in eligible_keys(state):
        weight = state[key]
        zeros += int((weight == 0).sum().item())
        total += weight.numel()
    if total == 0:
        raise ValueError("no eligible parameters found")
    return zeros / total


@torch.no_grad()
def predict_labels(model, tokenizer, texts, device="cuda", batch_size=256,
                   max_length=MAX_LENGTH) -> torch.Tensor:
    model.eval()
    predictions = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encoded = tokenizer(batch, truncation=True, max_length=max_length,
                            padding=True, return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded.items()}
        logits = model(**encoded).logits
        predictions.append(logits.argmax(dim=-1).detach().cpu())
    if not predictions:
        return torch.empty(0, dtype=torch.long)
    return torch.cat(predictions)


def accuracy(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    if predictions.numel() != labels.numel():
        raise ValueError("prediction/label size mismatch")
    if predictions.numel() == 0:
        return float("nan")
    return (predictions == labels.to(predictions.dtype)).float().mean().item()


def disagreement_mask(reference_predictions: torch.Tensor,
                      baseline_predictions: torch.Tensor) -> torch.Tensor:
    return reference_predictions != baseline_predictions
