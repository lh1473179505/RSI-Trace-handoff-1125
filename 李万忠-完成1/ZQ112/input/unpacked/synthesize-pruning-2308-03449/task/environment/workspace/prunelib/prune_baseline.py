"""Ordinary one-shot magnitude baseline for structured encoder pruning.

This is deliberately a simple, traceable recipe: score every structured unit by
the squared magnitude of the weights it owns, remove the globally lowest-scoring
units until the fixed FLOPs accounting reaches the target, and export.  It uses
no calibration examples and performs no weight reconstruction.  It exists so the
task starts from a real, non-vacuous baseline that a better recipe must beat.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from . import spec


def head_saliency(state: Dict, layer: int, head: int) -> float:
    import torch

    score = 0.0
    for key, index in spec.head_entries(layer, head):
        block = state[key][index].detach().float()
        score += float(torch.sum(block * block).item())
    return score


def neuron_saliency(state: Dict, layer: int, neuron: int) -> float:
    import torch

    score = 0.0
    for key, index in spec.neuron_entries(layer, neuron):
        block = state[key][index].detach().float()
        score += float(torch.sum(block * block).item())
    return score


def rank_units(state: Dict) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    heads: List[Tuple[float, int, int]] = []
    neurons: List[Tuple[float, int, int]] = []
    for layer in range(spec.NUM_LAYERS):
        for head in range(spec.NUM_HEADS):
            heads.append((head_saliency(state, layer, head), layer, head))
        for neuron in range(spec.INTERMEDIATE):
            neurons.append((neuron_saliency(state, layer, neuron), layer, neuron))
    heads.sort(key=lambda row: (row[0], row[1], row[2]))
    neurons.sort(key=lambda row: (row[0], row[1], row[2]))
    return [(l, h) for _, l, h in heads], [(l, n) for _, l, n in neurons]


def build_mask(state: Dict, target: float = spec.TARGET) -> Dict[str, object]:
    """Return the removed-unit sets and the accounting for one pruning pass."""
    num_heads, num_neurons = spec.choose_counts(target)
    ranked_heads, ranked_neurons = rank_units(state)
    removed_heads = ranked_heads[:num_heads]
    removed_neurons = ranked_neurons[:num_neurons]
    predicted = spec.compression(num_heads, num_neurons)
    spec.check_window({"compression": predicted})
    return {
        "removed_heads": removed_heads,
        "removed_neurons": removed_neurons,
        "requested_compression": target,
        "predicted_compression": predicted,
    }


def apply_mask(state: Dict, mask: Dict[str, object]) -> None:
    spec.zero_heads_(state, mask["removed_heads"])
    spec.zero_neurons_(state, mask["removed_neurons"])
