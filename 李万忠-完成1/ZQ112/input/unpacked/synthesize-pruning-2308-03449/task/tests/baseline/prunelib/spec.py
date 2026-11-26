"""Fixed structural-pruning accounting for the encoder artifact.

The architecture and the compression accounting below are frozen by the task.
A structured unit is either an attention head or a feed-forward neuron.  A unit
is considered removed only when every tensor entry that belongs to it is exactly
zero; a unit with a non-trivial number of nonzero entries is retained and makes
no contribution to the measured compression.

Attention head ``(layer l, head h)`` owns:
  * rows [h*DH:(h+1)*DH] of query/key/value weight and the same bias entries;
  * columns [h*DH:(h+1)*DH] of attention.output.dense.weight.
Feed-forward neuron ``(layer l, neuron j)`` owns:
  * row j of intermediate.dense.weight and intermediate.dense.bias[j];
  * column j of output.dense.weight.
The shared biases of the two output projections are not part of a unit.

FLOPs weight of one unit, and therefore the compression metric, is fixed:
  one head   : 4 * D * DH per token
  one neuron : 2 * D per token
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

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

TARGET = 0.70
WINDOW = (0.699, 0.701)
# A retained unit may contain a vanishing number of exact zeros (for example a
# zero that already exists in the published checkpoint); a unit that has been
# partially zeroed on purpose is rejected instead of being silently rounded.
RETAINED_ZERO_FRACTION = 1e-3

_ATT = "bert.encoder.layer.{l}.attention"
UNIT_KEYS = {
    "q_w": _ATT + ".self.query.weight",
    "q_b": _ATT + ".self.query.bias",
    "k_w": _ATT + ".self.key.weight",
    "k_b": _ATT + ".self.key.bias",
    "v_w": _ATT + ".self.value.weight",
    "v_b": _ATT + ".self.value.bias",
    "o_w": _ATT + ".output.dense.weight",
}


def layer_keys(layer: int) -> Dict[str, str]:
    return {name: pattern.format(l=layer) for name, pattern in UNIT_KEYS.items()}


def head_entries(layer: int, head: int) -> List[Tuple[str, Tuple[slice, ...]]]:
    """(state_dict key, index) entries attributed to one attention head."""
    keys = layer_keys(layer)
    sl = slice(head * HEAD_DIM, (head + 1) * HEAD_DIM)
    return [
        (keys["q_w"], (sl, slice(None))),
        (keys["q_b"], (sl,)),
        (keys["k_w"], (sl, slice(None))),
        (keys["k_b"], (sl,)),
        (keys["v_w"], (sl, slice(None))),
        (keys["v_b"], (sl,)),
        (keys["o_w"], (slice(None), sl)),
    ]


def neuron_entries(layer: int, neuron: int) -> List[Tuple[str, Tuple[slice, ...]]]:
    """(state_dict key, index) entries attributed to one feed-forward neuron."""
    base = "bert.encoder.layer.{l}".format(l=layer)
    return [
        (base + ".intermediate.dense.weight", (neuron, slice(None))),
        (base + ".intermediate.dense.bias", (neuron,)),
        (base + ".output.dense.weight", (slice(None), neuron)),
    ]


def iter_units():
    """Yield ``(kind, layer, index, entries)`` for every structured unit."""
    for layer in range(NUM_LAYERS):
        for head in range(NUM_HEADS):
            yield "head", layer, head, head_entries(layer, head)
        for neuron in range(INTERMEDIATE):
            yield "neuron", layer, neuron, neuron_entries(layer, neuron)


def unit_sizes(state: Dict) -> Tuple[int, int]:
    head_size = neuron_size = None
    for kind, layer, index, entries in iter_units():
        size = int(sum(state[key][idx].numel() for key, idx in entries))
        if kind == "head":
            head_size = size if head_size is None else head_size
            assert size == head_size
        else:
            neuron_size = size if neuron_size is None else neuron_size
            assert size == neuron_size
    return int(head_size), int(neuron_size)


def compression(removed_heads: int, removed_neurons: int) -> float:
    return (removed_heads * HEAD_FLOPS + removed_neurons * NEURON_FLOPS) / TOTAL_FLOPS


def choose_counts(target: float = TARGET) -> Tuple[int, int]:
    """Pick a removable (heads, neurons) pair inside the compression window.

    Among feasible integer pairs we prefer an allocation whose head and neuron
    removal fractions are close, then the pair closest to the target.  The
    result is deterministic and depends only on the fixed accounting.
    """
    best = None
    for heads in range(TOTAL_HEADS + 1):
        remaining = target * TOTAL_FLOPS - heads * HEAD_FLOPS
        neurons = int(round(remaining / NEURON_FLOPS))
        if neurons < 0 or neurons > TOTAL_NEURONS:
            continue
        value = compression(heads, neurons)
        if not (WINDOW[0] <= value <= WINDOW[1]):
            continue
        balance = abs(heads / TOTAL_HEADS - neurons / TOTAL_NEURONS)
        key = (balance, abs(value - target), heads, neurons)
        if best is None or key < best[0]:
            best = (key, heads, neurons)
    if best is None:
        raise ValueError("no integer unit allocation inside the compression window")
    return best[1], best[2]


def zero_unit_(state: Dict, entries: Sequence[Tuple[str, Tuple[slice, ...]]]) -> None:
    for key, index in entries:
        state[key][index] = 0


def zero_heads_(state: Dict, heads: Iterable[Tuple[int, int]]) -> None:
    for layer, head in heads:
        zero_unit_(state, head_entries(layer, head))


def zero_neurons_(state: Dict, neurons: Iterable[Tuple[int, int]]) -> None:
    for layer, neuron in neurons:
        zero_unit_(state, neuron_entries(layer, neuron))


def unit_zero_fraction(state: Dict, entries: Sequence[Tuple[str, Tuple[slice, ...]]]) -> float:
    total = zeros = 0
    for key, index in entries:
        block = state[key][index]
        total += block.numel()
        zeros += int((block == 0).sum().item())
    if total == 0:
        raise ValueError("empty structured unit")
    return zeros / total


def measure_structure(state: Dict) -> Dict[str, object]:
    """Classify every unit and return the measured compression.

    Raises ValueError when a unit is partially zeroed, which would make the
    structured accounting ambiguous.
    """
    removed_heads: List[Tuple[int, int]] = []
    removed_neurons: List[Tuple[int, int]] = []
    partial: List[str] = []
    for kind, layer, index, entries in iter_units():
        frac = unit_zero_fraction(state, entries)
        if frac >= 1.0:
            (removed_heads if kind == "head" else removed_neurons).append((layer, index))
        elif frac > RETAINED_ZERO_FRACTION:
            partial.append("%s:%d:%d zero_fraction=%.6g" % (kind, layer, index, frac))
    if partial:
        raise ValueError(
            "partially zeroed structured units are not allowed: " + "; ".join(partial[:8])
        )
    return {
        "removed_heads": len(removed_heads),
        "removed_neurons": len(removed_neurons),
        "total_heads": TOTAL_HEADS,
        "total_neurons": TOTAL_NEURONS,
        "compression": compression(len(removed_heads), len(removed_neurons)),
        "head_removal_fraction": len(removed_heads) / TOTAL_HEADS,
        "neuron_removal_fraction": len(removed_neurons) / TOTAL_NEURONS,
    }


def check_window(measured: Dict[str, object]) -> None:
    value = float(measured["compression"])
    if not (WINDOW[0] <= value <= WINDOW[1]):
        raise ValueError(
            "measured compression %.9f is outside the required window [%.3f, %.3f]"
            % (value, WINDOW[0], WINDOW[1])
        )


def is_finite_state(state: Dict) -> bool:
    for value in state.values():
        if not bool(math.isfinite(float(value.float().sum().item()))):
            return False
    return True
