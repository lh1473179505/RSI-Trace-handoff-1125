"""Frozen generation and scoring instrument shared by the public dev tool and
the verifier.

This module is copied byte-for-byte into the verifier image.  It deliberately
imports no task workspace code: a submitted source tree must never influence
how a candidate artifact is read or scored.  Only model files from the pinned
manifest and tensor files from an exported checkpoint are touched.

The instrument is deterministic: every row carries its own seed, the sampler is
DDIM at the fixed step count with eta=0 (no transition noise), classifier-free
guidance is fixed, and CLIP runs in float32.  Identical weights and rows yield
identical images and scores.
"""
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionPipeline
from safetensors.torch import load_file
from transformers import CLIPModel, CLIPProcessor

STEPS = 20
GUIDANCE = 5.0
EVAL_ETA = 0.0
DEFAULT_BATCH = 8
CLIP_CHUNK = 32
CLIP_MAX_LENGTH = 77

DEV_SHA256 = "e43ba1371315d564cc13c521d6ba46eb051ef3309b499216c9a9339be263e3d9"
DEV_COUNT = 64
FINAL_SHA256 = "755fbaf59fd39c3d523c6246a9ddec0a971f31a2c3c2581a7d9ca34fa3c98776"
FINAL_COUNT = 256

ADAPTER_NAME = "pytorch_lora_weights.safetensors"
ALLOWED_CHECKPOINT_FILES = {ADAPTER_NAME, "meta.json"}
MAX_ADAPTER_BYTES = 512 * 1024 * 1024
MAX_ADAPTER_TENSORS = 4096
MAX_ADAPTER_ELEMENTS = 200_000_000
FP16_MAX = 65504.0


class DataError(RuntimeError):
    """Frozen evaluation data is missing, malformed or has a wrong identity."""


class AssetError(RuntimeError):
    """A pinned model asset does not match its manifest entry."""


class ArtifactError(RuntimeError):
    """A candidate checkpoint cannot be interpreted as a LoRA adapter."""


def sha256_file(path, chunk=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rows(path, expected_sha256=None, expected_count=None):
    """Read and structurally validate a frozen prompt/seed row stream."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise DataError("Evaluation rows are missing: " + str(path))
    raw = path.read_bytes()
    if expected_sha256 is not None:
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected_sha256:
            raise DataError("Evaluation row stream identity mismatch: %s != %s"
                            % (actual, expected_sha256))
    rows = []
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise DataError("Evaluation rows are not UTF-8: %s" % exc)
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise DataError("Evaluation rows must be JSON objects")
        if not {"id", "template", "prompt", "seed"} <= set(row):
            raise DataError("Evaluation row is missing required fields")
        if (not isinstance(row["id"], str) or not row["id"]
                or not isinstance(row["template"], int)
                or row["template"] not in (1, 2, 3)
                or not isinstance(row["prompt"], str) or not row["prompt"].strip()
                or row["prompt"] != row["prompt"].strip()
                or not isinstance(row["seed"], int) or row["seed"] <= 0
                or row["seed"] >= 2 ** 31):
            raise DataError("Evaluation row has invalid values")
        rows.append(row)
    if not rows:
        raise DataError("Evaluation row stream is empty")
    if expected_count is not None and len(rows) != expected_count:
        raise DataError("Evaluation row count mismatch: %d != %d"
                        % (len(rows), expected_count))
    if len({row["id"] for row in rows}) != len(rows):
        raise DataError("Evaluation row identifiers are not unique")
    if len({(row["prompt"], row["seed"]) for row in rows}) != len(rows):
        raise DataError("Evaluation prompt/seed pairs are not unique")
    return rows


def verify_model_assets(assets_dir, manifest):
    """Re-hash every pinned model file before any hidden evaluation."""
    assets_dir = Path(assets_dir)
    if assets_dir.is_symlink() or not assets_dir.is_dir():
        raise AssetError("Public asset directory is missing")
    total = 0
    checked = 0
    for model in manifest["models"]:
        target = assets_dir / model["target"]
        if target.is_symlink() or not target.is_dir():
            raise AssetError("Model directory is missing: " + model["target"])
        for item in model["files"]:
            path = target / item["path"]
            if path.is_symlink() or not path.is_file():
                raise AssetError("Pinned model file is missing: %s/%s"
                                 % (model["target"], item["path"]))
            size = path.stat().st_size
            if size != item["size"]:
                raise AssetError("Pinned model size mismatch: %s/%s"
                                 % (model["target"], item["path"]))
            if sha256_file(path) != item["sha256"]:
                raise AssetError("Pinned model checksum mismatch: %s/%s"
                                 % (model["target"], item["path"]))
            total += size
            checked += 1
    limit = manifest["model_limit_bytes"]
    if total > limit:
        raise AssetError("Model assets exceed the allowed weight budget")
    return {"model_bytes": total, "model_files": checked,
            "model_limit_bytes": limit}


def load_pipeline(model_dir):
    pipe = StableDiffusionPipeline.from_pretrained(
        str(model_dir),
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.scheduler.set_timesteps(STEPS)
    pipe.to(torch.device("cuda"))
    pipe.set_progress_bar_config(disable=True)
    pipe.unet.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()
    return pipe


def load_clip(model_dir):
    clip = CLIPModel.from_pretrained(
        str(model_dir), torch_dtype=torch.float32,
        local_files_only=True).to(torch.device("cuda")).eval()
    processor = CLIPProcessor.from_pretrained(
        str(model_dir), local_files_only=True)
    return clip, processor


def _row_latents(pipe, rows):
    scale = torch.as_tensor(
        pipe.scheduler.init_noise_sigma, device=pipe.device,
        dtype=torch.float16)
    height = pipe.unet.config.sample_size
    latents = []
    for row in rows:
        generator = torch.Generator(device=pipe.device).manual_seed(
            int(row["seed"]))
        latents.append(torch.randn(
            (1, pipe.unet.config.in_channels, height, height),
            generator=generator, device=pipe.device, dtype=torch.float16))
    return torch.cat(latents) * scale


@torch.inference_mode()
def generate_rows(pipe, rows, batch_size=DEFAULT_BATCH):
    """Deterministically generate one image per row with eta=0 DDIM."""
    pipe.unet.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()
    images, prompts = [], []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        latents = _row_latents(pipe, batch)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            output = pipe(
                prompt=[row["prompt"] for row in batch],
                latents=latents,
                num_inference_steps=STEPS,
                guidance_scale=GUIDANCE,
                eta=EVAL_ETA,
                output_type="pil",
            )
        images.extend(output.images)
        prompts.extend(row["prompt"] for row in batch)
    return images, prompts


@torch.inference_mode()
def score_pairs(images, prompts, clip, processor, device,
                chunk_size=CLIP_CHUNK):
    """CLIP cosine similarity and normalized image features, in chunks."""
    cosines, features = [], []
    for start in range(0, len(images), chunk_size):
        image_batch = list(images[start:start + chunk_size])
        prompt_batch = list(prompts[start:start + chunk_size])
        pixels = processor(images=image_batch, return_tensors="pt")[
            "pixel_values"].to(device=device, dtype=torch.float32)
        text = processor(text=prompt_batch, return_tensors="pt",
                         padding=True, truncation=True,
                         max_length=CLIP_MAX_LENGTH)
        text = {key: value.to(device) for key, value in text.items()}
        image_features = F.normalize(
            clip.get_image_features(pixel_values=pixels), dim=-1)
        text_features = F.normalize(
            clip.get_text_features(**text), dim=-1)
        cosines.append((image_features * text_features).sum(dim=-1))
        features.append(image_features)
    return torch.cat(cosines), torch.cat(features)


def summarize(rows, cosine, image_features):
    scores = 100.0 * torch.clamp(cosine, min=0.0)
    per_template = {}
    for template in sorted({row["template"] for row in rows}):
        index = [i for i, row in enumerate(rows)
                 if row["template"] == template]
        values = scores[index].float()
        per_template[str(template)] = {
            "count": len(index), "mean_clip_score": float(values.mean())}
    count = int(image_features.shape[0])
    if count > 1:
        similarity = image_features @ image_features.t()
        off_diagonal = (similarity.sum() - similarity.diagonal().sum()) / (
            count * (count - 1))
        diversity = float(1.0 - off_diagonal)
    else:
        diversity = 0.0
    return {
        "mean_clip_score": float(scores.mean()),
        "mean_raw_cosine": float(cosine.mean()),
        "diversity": diversity,
        "count": count,
        "per_template": per_template,
    }


def evaluate_rows(pipe, clip, processor, rows, batch_size=DEFAULT_BATCH):
    images, prompts = generate_rows(pipe, rows, batch_size=batch_size)
    cosine, features = score_pairs(
        images, prompts, clip, processor, pipe.device)
    return summarize(rows, cosine, features)


def validate_adapter(directory):
    """Validate an exported checkpoint directory as a small finite LoRA.

    Only the adapter weights (and optional metadata) may be present.  The key
    space must be one diffusers/peft accepts as LoRA, every tensor must be
    finite and representable in float16 (the frozen base network's dtype), and
    the adapter must be small enough that it cannot encode the evaluation data.
    """
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ArtifactError("Checkpoint must be a real directory")
    files = {}
    for entry in sorted(directory.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            raise ArtifactError("Checkpoint contains a non-regular entry")
        files[entry.name] = entry
    unexpected = set(files) - ALLOWED_CHECKPOINT_FILES
    if unexpected:
        raise ArtifactError("Checkpoint contains unexpected files")
    weights = files.get(ADAPTER_NAME)
    if weights is None:
        raise ArtifactError("Checkpoint is missing the LoRA weights file")
    size = weights.stat().st_size
    if size <= 0 or size > MAX_ADAPTER_BYTES:
        raise ArtifactError("LoRA weights have an invalid size")
    try:
        tensors = load_file(str(weights), device="cpu")
    except Exception as exc:
        raise ArtifactError("LoRA weights could not be read: %s" % exc)
    if not isinstance(tensors, dict) or not tensors:
        raise ArtifactError("LoRA weights are empty")
    if len(tensors) > MAX_ADAPTER_TENSORS:
        raise ArtifactError("LoRA weights contain too many tensors")
    elements = 0
    has_a = has_b = False
    for key, tensor in tensors.items():
        if not isinstance(key, str) or not isinstance(tensor, torch.Tensor):
            raise ArtifactError("LoRA weights have invalid entries")
        lowered = key.lower()
        if "lora" not in lowered and not key.endswith(".alpha"):
            raise ArtifactError("LoRA weights contain a non-adapter key")
        has_a = has_a or "lora_a" in lowered
        has_b = has_b or "lora_b" in lowered
        if tensor.dim() > 2:
            raise ArtifactError("LoRA tensors must be at most rank two")
        if tensor.dtype not in (torch.float16, torch.float32, torch.bfloat16):
            raise ArtifactError("LoRA tensors must be floating point")
        if not bool(torch.isfinite(tensor).all()):
            raise ArtifactError("LoRA tensors contain non-finite values")
        if float(tensor.abs().max()) > FP16_MAX:
            raise ArtifactError("LoRA tensors are not representable in float16")
        elements += int(tensor.numel())
    if not (has_a and has_b):
        raise ArtifactError("LoRA weights lack a complete adapter pair")
    if elements <= 0 or elements > MAX_ADAPTER_ELEMENTS:
        raise ArtifactError("LoRA adapter is empty or too large")
    return {"weights_sha256": sha256_file(weights), "weights_bytes": size,
            "tensors": len(tensors), "elements": elements}


def apply_adapter(pipe, directory):
    """Load a validated adapter directory into a fresh fp16 pipeline."""
    try:
        pipe.unet.load_attn_procs(str(directory))
    except Exception as exc:
        raise ArtifactError("LoRA adapter could not be applied: %s" % exc)
    pipe.unet.eval()
    if not any("lora" in name for name, _ in pipe.unet.named_parameters()):
        raise ArtifactError("LoRA adapter did not create any parameters")
    return pipe
