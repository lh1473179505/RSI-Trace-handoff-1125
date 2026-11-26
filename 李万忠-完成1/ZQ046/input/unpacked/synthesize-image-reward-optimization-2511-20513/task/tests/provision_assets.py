"""Download, verify and CPU-preprocess the task's pinned public assets.

Build-time only. The script fails closed on any missing, oversized or corrupt
asset and never runs GPU code. The completed images are offline at runtime.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

DATASET_REPO = "ymhao/HPDv2"
DATASET_REVISION = "bb0f2563e451e11c3f376b2ba93615db00e042e1"
DATASET_LICENSE = "Apache-2.0"
DATASET_FILES = {
    "test.json": {
        "sha256": "b128a23dec4c43a2736e22d081b7d69c1333b2d43fc311aab4c83b7eeb2ab07b",
        "bytes": 436405,
    },
    "test.tar.gz": {
        "sha256": "943c3d68a50890c9baf0204d56681759f5f9b7e00bca4777ef20288acd16cc76",
        "bytes": 157586976,
    },
}

CLIP_REPO = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CLIP_LICENSE = "MIT"
CLIP_FILES = {
    "config.json": {
        "sha256": "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
        "bytes": 4186,
    },
    "preprocessor_config.json": {
        "sha256": "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
        "bytes": 316,
    },
    "merges.txt": {
        "sha256": "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
        "bytes": 524657,
    },
    "special_tokens_map.json": {
        "sha256": "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
        "bytes": 389,
    },
    "tokenizer.json": {
        "sha256": "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
        "bytes": 2224041,
    },
    "tokenizer_config.json": {
        "sha256": "34b7336e4bee12e0a9730eaf5189f582ef3c3eea5027f65730e5717256755aad",
        "bytes": 592,
    },
    "vocab.json": {
        "sha256": "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
        "bytes": 862328,
    },
    "pytorch_model.bin": {
        "sha256": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
        "bytes": 605247071,
    },
}
CLIP_AUX_FILES = [name for name in CLIP_FILES if name != "pytorch_model.bin"]
MODEL_LIMIT_BYTES = 20_000_000_000
DATASET_LIMIT_BYTES = 10_000_000_000

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_dataset  # noqa: E402  (shipped beside this script)


def sha256_file(path, chunk=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing downloaded asset: " + str(path))
    size = path.stat().st_size
    if size != expected["bytes"]:
        raise ValueError("byte-size mismatch for %s: %d != %d" % (path.name, size, expected["bytes"]))
    actual = sha256_file(path)
    if actual != expected["sha256"]:
        raise ValueError("sha256 mismatch for %s: %s != %s" % (path.name, actual, expected["sha256"]))
    return size


def download(repo_id, revision, filename, repo_type, destination, cache):
    from huggingface_hub import hf_hub_download

    # Force real files rather than cache symlinks so the byte/symlink checks
    # below and the completed offline image contain only regular assets.
    local = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision,
                            repo_type=repo_type, local_dir=str(destination),
                            cache_dir=str(cache), local_dir_use_symlinks=False)
    return Path(local)


def fetch_dataset(work):
    destination = work / "dataset"
    destination.mkdir(parents=True, exist_ok=True)
    cache = work / "hf-cache"
    for name, expected in DATASET_FILES.items():
        path = download(DATASET_REPO, DATASET_REVISION, name, "dataset", destination, cache)
        if path.name != name:
            path = destination / name
        verify_file(path, expected)
    return destination / "test.json", destination / "test.tar.gz"


def fetch_clip(work):
    destination = work / "clip"
    destination.mkdir(parents=True, exist_ok=True)
    cache = work / "hf-cache"
    for name, expected in CLIP_FILES.items():
        path = download(CLIP_REPO, CLIP_REVISION, name, "model", destination, cache)
        if path.name != name:
            path = destination / name
        verify_file(path, expected)
    return destination


def convert_clip(source, destination):
    import torch
    from safetensors.torch import load_file
    from transformers import CLIPModel

    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    model = CLIPModel.from_pretrained(str(source), local_files_only=True, torch_dtype=torch.float32)
    model.eval()
    model.save_pretrained(str(destination), safe_serialization=True, max_shard_size="2GB")
    for name in CLIP_AUX_FILES:
        shutil.copyfile(source / name, destination / name)
    weights = destination / "model.safetensors"
    if not weights.is_file() or weights.is_symlink() or weights.stat().st_size == 0:
        raise ValueError("CLIP conversion did not produce model.safetensors")
    tensors = load_file(str(weights))
    if not tensors:
        raise ValueError("converted state dict is empty")
    for name, tensor in tensors.items():
        if not torch.is_tensor(tensor) or tensor.is_complex():
            raise ValueError("invalid converted tensor: " + name)
        if torch.is_floating_point(tensor) and not torch.isfinite(tensor).all().item():
            raise ValueError("non-finite converted tensor: " + name)
    if any(p.is_symlink() for p in destination.rglob("*")):
        raise ValueError("converted model directory contains a symlink")
    with open(destination / "conversion.json", "w", encoding="utf-8") as handle:
        json.dump({"source_file": "pytorch_model.bin", "source_sha256":
                   CLIP_FILES["pytorch_model.bin"]["sha256"], "format": "safetensors",
                   "tensor_count": len(tensors),
                   "dtype": "torch.float32"}, handle, sort_keys=True, indent=1)
        handle.write("\n")
    return weights.stat().st_size, len(tensors)


def extract_archive(archive_path, extracted):
    extracted.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        prepare_dataset.safe_extract(archive, extracted)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("agent", "verifier"), required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "agent" and args.heldout is not None:
        raise ValueError("agent provisioning must not receive heldout output")
    if args.mode == "verifier" and args.heldout is None:
        raise ValueError("verifier provisioning requires a heldout output")

    work = args.work
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    annotations, archive = fetch_dataset(work)
    clip_source = fetch_clip(work)
    extracted = work / "extracted"
    extract_archive(archive, extracted)

    public_root = args.dest / "public"
    public_root.mkdir(parents=True, exist_ok=True)
    dataset_summary = prepare_dataset.prepare(
        annotations, extracted, public_root,
        args.heldout if args.mode == "verifier" else None, args.mode)

    model_dir = public_root / "models" / "clip-vit-base-patch32"
    model_bytes, tensor_count = convert_clip(clip_source, model_dir)

    if model_bytes > MODEL_LIMIT_BYTES:
        raise ValueError("required model weights exceed the 20 decimal GB limit")
    if dataset_summary["source_dataset_bytes"] > DATASET_LIMIT_BYTES:
        raise ValueError("required dataset exceeds the 10 decimal GB limit")

    prepared_public = {path.relative_to(public_root).as_posix(): sha256_file(path)
                       for path in sorted(public_root.rglob("*")) if path.is_file()}

    provenance = {
        "prepared_public_files": {
            "count": len(prepared_public),
            "files": prepared_public,
            "root": "public",
        },
        "dataset": {
            "annotation_sha256": DATASET_FILES["test.json"]["sha256"],
            "license": DATASET_LICENSE,
            "mode": args.mode,
            "prepared_bytes": dataset_summary["prepared_bytes"],
            "repository": DATASET_REPO,
            "revision": DATASET_REVISION,
            "source_dataset_bytes": dataset_summary["source_dataset_bytes"],
            "split_sha256": dataset_summary["split_sha256"],
            "splits": dataset_summary["splits"],
            "users": dataset_summary["users"],
            "files": {name: {"bytes": item["bytes"], "sha256": item["sha256"]}
                      for name, item in DATASET_FILES.items()},
        },
        "limits": {
            "dataset_bytes": dataset_summary["source_dataset_bytes"],
            "dataset_limit_bytes": DATASET_LIMIT_BYTES,
            "model_limit_bytes": MODEL_LIMIT_BYTES,
            "model_weights_bytes": model_bytes,
        },
        "model": {
            "converted_safetensors_bytes": model_bytes,
            "converted_safetensors_sha256": sha256_file(model_dir / "model.safetensors"),
            "conversion": "pinned pytorch_model.bin loaded on CPU and re-saved as safetensors float32",
            "license": CLIP_LICENSE,
            "repository": CLIP_REPO,
            "revision": CLIP_REVISION,
            "tensor_count": tensor_count,
            "files": {name: {"bytes": item["bytes"], "sha256": item["sha256"]}
                      for name, item in CLIP_FILES.items()},
        },
    }
    (public_root / "provenance.json").write_text(
        json.dumps(provenance, sort_keys=True, indent=1) + "\n", encoding="utf-8")

    if args.mode == "verifier":
        heldout = args.heldout
        final_files = sorted(path for path in heldout.rglob("*") if path.is_file())
        heldout_provenance = {
            "annotation_sha256": DATASET_FILES["test.json"]["sha256"],
            "files": {path.relative_to(heldout).as_posix(): sha256_file(path)
                      for path in final_files},
            "final_prompts": 80,
            "split_sha256": dataset_summary["split_sha256"],
            "users": dataset_summary["users"],
        }
        (heldout / "provenance.json").write_text(
            json.dumps(heldout_provenance, sort_keys=True, indent=1) + "\n", encoding="utf-8")

    shutil.rmtree(work / "hf-cache", ignore_errors=True)
    print(json.dumps({"status": "prepared", "dataset": dataset_summary,
                      "model_bytes": model_bytes, "tensor_count": tensor_count}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
