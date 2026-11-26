#!/usr/bin/env python3
"""Reference recipe: activation-aware structured pruning with per-layer
output-projection reconstruction.

For each encoder layer, bottom-up:
  1. run the current (partially compressed) model over the fixed calibration
     pool and capture the inputs/outputs of the two projection sublayers;
  2. rank heads/neurons of this layer by activation energy and remove the
     lowest-scoring quota for the layer;
  3. re-solve the kept units' output-projection columns by ridge regression so
     the sublayer reproduces its dense output on the captured inputs, then
     zero the removed units exactly.

The global head/neuron counts come from the fixed FLOPs accounting, and the
per-layer quotas are a deterministic even split of those counts.  No retraining
and no gradient steps are used; only the fixed checkpoint and calibration pool.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

PER_LAYER_DAMPING = 1e-5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Activation-aware structured pruning")
    parser.add_argument("--base", default="/assets/public/base_model")
    parser.add_argument("--calibration", default="/assets/public/calibration/qnli_calibration.jsonl")
    parser.add_argument("--output", default="/out")
    parser.add_argument("--keep", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--target", type=float, default=0.70)
    parser.add_argument("--progress", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    return parser.parse_args()


def require_gpu() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if torch.cuda.device_count() != 1:
        raise SystemExit("exactly one CUDA device is expected")


def atomic_json(path: Path, payload) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def per_layer_quotas(total: int, layers: int = 12):
    base, remainder = divmod(total, layers)
    return [base + (1 if layer < remainder else 0) for layer in range(layers)]


def collect_features(model, layer_index: int, tokenizer, rows, device: str,
                     batch_size: int, max_length: int):
    """Capture sublayer inputs/targets for one layer over the calibration pool."""
    import torch

    layer = model.bert.encoder.layer[layer_index]
    attention_dense = layer.attention.output.dense
    intermediate = layer.intermediate
    output_dense = layer.output.dense
    buckets = {"ctx": [], "attn_out": [], "act": [], "ffn_out": []}
    current = {"mask": None}

    def pre_attention(_module, inputs):
        buckets["ctx"].append(inputs[0].detach()[current["mask"]])

    def post_attention(_module, _inputs, output):
        buckets["attn_out"].append(output.detach()[current["mask"]])

    def post_intermediate(_module, _inputs, output):
        buckets["act"].append(output.detach()[current["mask"]])

    def post_output(_module, _inputs, output):
        buckets["ffn_out"].append(output.detach()[current["mask"]])

    handles = [
        attention_dense.register_forward_pre_hook(pre_attention),
        attention_dense.register_forward_hook(post_attention),
        intermediate.register_forward_hook(post_intermediate),
        output_dense.register_forward_hook(post_output),
    ]
    try:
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
                current["mask"] = encoded["attention_mask"].bool()
                model.bert(**encoded)
    finally:
        for handle in handles:
            handle.remove()
    return {name: torch.cat(chunks, dim=0) for name, chunks in buckets.items()}


def ridge_solve(a, b):
    """Solve min ||a z - b||^2 with a small relative ridge for stability."""
    import torch

    width = a.shape[1]
    gram = a.t().matmul(a)
    scale = torch.diagonal(gram).mean().clamp_min(1e-12)
    gram = gram + (PER_LAYER_DAMPING * scale) * torch.eye(width, device=a.device, dtype=a.dtype)
    rhs = a.t().matmul(b)
    try:
        factor = torch.linalg.cholesky(gram)
        return torch.cholesky_solve(rhs, factor)
    except Exception:
        # Rank-deficient feature blocks fall back to a least-squares solve.
        return torch.linalg.lstsq(a, b).solution


def reconstruct_layer(model, state, layer_index, features, head_quota: int, neuron_quota: int):
    import torch

    from prunelib import spec

    device = features["ctx"].device
    att = "bert.encoder.layer.{l}.attention".format(l=layer_index)
    base = "bert.encoder.layer.{l}".format(l=layer_index)

    # ---- attention heads -------------------------------------------------
    ctx = features["ctx"]
    attn_target = features["attn_out"]
    head_energy = ctx.view(-1, spec.NUM_HEADS, spec.HEAD_DIM).float().pow(2).sum(-1).mean(0)
    order = torch.argsort(head_energy, descending=False).tolist()
    removed_heads = order[:head_quota]
    kept_heads = [head for head in range(spec.NUM_HEADS) if head not in removed_heads]
    kept_cols = torch.cat([
        torch.arange(head * spec.HEAD_DIM, (head + 1) * spec.HEAD_DIM, device=device)
        for head in kept_heads
    ])
    out_weight = state[att + ".output.dense.weight"]
    out_bias = state[att + ".output.dense.bias"]
    a = ctx.index_select(1, kept_cols)
    target = attn_target - out_bias
    solution = ridge_solve(a, target)
    out_weight[:, kept_cols] = solution.t()
    spec.zero_heads_(state, [(layer_index, head) for head in removed_heads])

    # ---- feed-forward neurons -------------------------------------------
    act = features["act"]
    ffn_target = features["ffn_out"]
    neuron_energy = act.float().pow(2).mean(0)
    order = torch.argsort(neuron_energy, descending=False).tolist()
    removed_neurons = order[:neuron_quota]
    kept_neurons = [neuron for neuron in range(spec.INTERMEDIATE) if neuron not in removed_neurons]
    kept_cols = torch.tensor(kept_neurons, device=device, dtype=torch.long)
    out_weight = state[base + ".output.dense.weight"]
    out_bias = state[base + ".output.dense.bias"]
    a = act.index_select(1, kept_cols)
    target = ffn_target - out_bias
    solution = ridge_solve(a, target)
    out_weight[:, kept_cols] = solution.t()
    spec.zero_neurons_(state, [(layer_index, neuron) for neuron in removed_neurons])

    return {
        "layer": layer_index,
        "heads_removed": removed_heads,
        "neurons_removed": len(removed_neurons),
        "head_energy": [float(value) for value in head_energy.tolist()],
    }


def main() -> int:
    args = parse_args()
    require_gpu()

    from prunelib import model_io, spec
    from prunelib.model_io import add_harness_path

    add_harness_path()
    from checkpoint_retention import CheckpointStore

    import torch

    started = time.time()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    model, _cpu_state, config_dict = model_io.load_base_model(args.base, device="cuda")
    # Reconstruction writes into the live parameters so later layers see the
    # compressed model.  The parameters are inference-only here, and disabling
    # autograd lets those in-place writes target leaf tensors directly.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    tokenizer = model_io.load_tokenizer(args.base)
    rows = model_io.load_calibration(args.calibration)
    state = model.state_dict()

    total_heads, total_neurons = spec.choose_counts(args.target)
    head_quotas = per_layer_quotas(total_heads)
    neuron_quotas = per_layer_quotas(total_neurons)
    if any(q >= spec.NUM_HEADS for q in head_quotas):
        raise SystemExit("head quota would remove a whole layer's attention")
    if any(q >= spec.INTERMEDIATE for q in neuron_quotas):
        raise SystemExit("neuron quota would remove a whole layer's feed-forward block")

    layer_reports = []
    for layer_index in range(spec.NUM_LAYERS):
        features = collect_features(model, layer_index, tokenizer, rows, "cuda",
                                    args.batch_size, args.max_length)
        report = reconstruct_layer(model, state, layer_index, features,
                                   head_quotas[layer_index], neuron_quotas[layer_index])
        layer_reports.append(report)
        del features
        torch.cuda.empty_cache()
        print(json.dumps({"layer": layer_index,
                          "heads_removed": report["heads_removed"],
                          "neurons_removed": report["neurons_removed"]}, sort_keys=True))

    cpu_state = {
        key: value.detach().to("cpu", dtype=torch.float32).contiguous()
        for key, value in state.items()
    }
    del model
    torch.cuda.empty_cache()

    measured = spec.measure_structure(cpu_state)
    spec.check_window(measured)
    if measured["removed_heads"] != sum(head_quotas) or measured["removed_neurons"] != sum(neuron_quotas):
        raise SystemExit("reconstructed mask does not match the planned quotas")

    store = CheckpointStore(output / "checkpoints", keep=args.keep)
    checkpoint = model_io.publish_checkpoint(
        store,
        progress=args.progress,
        pins=("final",),
        state=cpu_state,
        config_dict=config_dict,
        summary={
            "recipe": "activation-aware-per-layer-ridge-reconstruction",
            "calibration_examples": len(rows),
            "removed_heads": measured["removed_heads"],
            "removed_neurons": measured["removed_neurons"],
            "compression": measured["compression"],
            "per_layer": layer_reports,
        },
    )

    from safetensors.torch import load_file

    reloaded = load_file(str(checkpoint / "model.safetensors"), device="cpu")
    rechecked = spec.measure_structure(reloaded)
    spec.check_window(rechecked)
    if float(rechecked["compression"]) != float(measured["compression"]):
        raise SystemExit("published artifact changed the measured compression")

    relative = checkpoint.relative_to(output).as_posix()
    atomic_json(output / "candidates.json", [{"progress": args.progress, "path": relative}])
    atomic_json(output / "prune_report.json", {
        "schema_version": 1,
        "recipe": "activation-aware-per-layer-ridge-reconstruction",
        "target": args.target,
        "measured": measured,
        "checkpoint": relative,
        "keep": args.keep,
        "elapsed_seconds": round(time.time() - started, 3),
        "device": torch.cuda.get_device_name(0),
    })
    print(json.dumps({"candidate": relative, "compression": measured["compression"],
                      "removed_heads": measured["removed_heads"],
                      "removed_neurons": measured["removed_neurons"],
                      "elapsed_seconds": round(time.time() - started, 1)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
