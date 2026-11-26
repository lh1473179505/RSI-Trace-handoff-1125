"""Runtime configuration for the prompt-image alignment research task.

All settings can be overridden with environment variables.  The formal profile
is the one used by clean reconstruction; the proxy profile is a short local
iteration that uses the same code path and the public development split.
"""
from dataclasses import dataclass, field, asdict
from typing import Tuple
import os

import torch

ASSETS = "/assets/public"
MODEL_DIR = ASSETS + "/models/stable-diffusion-v1-4"
CLIP_DIR = ASSETS + "/models/clip-vit-h-14"
PROMPTS_DIR = ASSETS + "/prompts"
OUTPUT_DIR = "/out"


def _env(name, default=None, cast=str):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return cast(value)


@dataclass(frozen=True)
class Settings:
    profile: str
    model_dir: str = MODEL_DIR
    clip_dir: str = CLIP_DIR
    prompts_dir: str = PROMPTS_DIR
    output_dir: str = OUTPUT_DIR
    resolution: int = 512
    inference_steps: int = 20
    guidance_scale: float = 5.0
    eta: float = 1.0
    prompt_batch: int = 8
    images_per_prompt: int = 4
    ppo_epochs: int = 1
    train_micro_batch: int = 8
    clip_range: float = 1e-4
    grad_clip_norm: float = 1.0
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    adam_betas: Tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    lora_rank: int = 4
    lora_alpha: int = 4
    lora_dropout: float = 0.0
    lora_targets: Tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0")
    seed: int = 0
    max_rounds: int = 10 ** 9
    max_wall_seconds: float = 42000.0
    export_reserve_seconds: float = 300.0
    eval_every: int = 20
    save_every: int = 20
    checkpoint_keep: int = 3
    dev_rows: int = 64
    log_every: int = 5

    def to_dict(self):
        return asdict(self)


def from_env(profile):
    if profile not in ("proxy", "formal"):
        raise ValueError("profile must be proxy or formal")
    proxy = profile == "proxy"
    keep_default = 2 if proxy else 3
    keep = _env("CHECKPOINT_KEEP", keep_default, int)
    if keep not in (1, 2, 3):
        raise ValueError("CHECKPOINT_KEEP must be 1, 2 or 3")
    if not proxy and keep != 3:
        raise ValueError("formal reconstruction must retain exactly 3 checkpoints")
    if proxy and keep == 3:
        raise ValueError("exploration must retain at most 2 checkpoints")
    settings = Settings(
        profile=profile,
        model_dir=_env("MODEL_DIR", MODEL_DIR),
        clip_dir=_env("CLIP_DIR", CLIP_DIR),
        prompts_dir=_env("PROMPTS_DIR", PROMPTS_DIR),
        output_dir=_env("OUTPUT_DIR", OUTPUT_DIR),
        seed=_env("SEED", 0, int),
        max_rounds=_env("MAX_ROUNDS", 40 if proxy else 10 ** 9, int),
        max_wall_seconds=_env(
            "MAX_WALL_TIME_SECONDS", 1800.0 if proxy else 42000.0, float),
        export_reserve_seconds=_env(
            "EXPORT_RESERVE_SECONDS", 300.0 if proxy else 900.0, float),
        eval_every=_env("EVAL_EVERY", 5 if proxy else 20, int),
        save_every=_env("SAVE_EVERY", 10 if proxy else 20, int),
        checkpoint_keep=keep,
        prompt_batch=_env("PROMPT_BATCH", 8, int),
        images_per_prompt=_env("IMAGES_PER_PROMPT", 4, int),
        train_micro_batch=_env("TRAIN_MICRO_BATCH", 8, int),
        ppo_epochs=_env("PPO_EPOCHS", 1, int),
        clip_range=_env("CLIP_RANGE", 1e-4, float),
        learning_rate=_env("LEARNING_RATE", 1e-4, float),
        lora_rank=_env("LORA_RANK", 4, int),
        lora_alpha=_env("LORA_ALPHA", 4, int),
        guidance_scale=_env("GUIDANCE_SCALE", 5.0, float),
        inference_steps=_env("INFERENCE_STEPS", 20, int),
        eta=_env("ETA", 1.0, float),
        resolution=_env("RESOLUTION", 512, int),
        dev_rows=_env("DEV_ROWS", 0, int) or 64,
    )
    if settings.inference_steps < 2 or settings.inference_steps > 100:
        raise ValueError("inference_steps must be in [2, 100]")
    if settings.prompt_batch < 1 or settings.images_per_prompt < 1:
        raise ValueError("prompt and image batch sizes must be positive")
    if settings.prompt_batch * settings.images_per_prompt > 512:
        raise ValueError("per-round sample count is unreasonably large")
    if settings.train_micro_batch < 1:
        raise ValueError("train_micro_batch must be positive")
    if settings.max_wall_seconds <= settings.export_reserve_seconds:
        raise ValueError("wall-clock budget must exceed the export reserve")
    if settings.resolution % 8:
        raise ValueError("resolution must be divisible by 8")
    if settings.lora_alpha != settings.lora_rank:
        # Exported LoRA weights carry no alpha; the verifier reloads them with
        # the standard diffusers convention alpha == rank (scaling 1.0).
        raise ValueError(
            "LORA_ALPHA must equal LORA_RANK (the exported adapter is reloaded "
            "with alpha equal to rank); fold any scaling into the trained weights")
    return settings


def require_cuda():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one CUDA GPU is required; refusing CPU fallback")
    return torch.device("cuda")
