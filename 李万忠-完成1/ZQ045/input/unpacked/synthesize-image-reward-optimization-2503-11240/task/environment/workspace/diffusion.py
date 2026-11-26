"""Stable Diffusion loading, LoRA attachment, and differentiable DDIM steps.

The sampler uses DDIM with 20 inference steps, an initial noise scale of one,
and stochastic transitions weighted by eta (1.0 for training).  Per-step Gaussian log-probabilities are exposed so a policy-gradient
trainer can update the transition distribution without importing a framework.
"""
import math
from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from peft import LoraConfig


def load_pipeline(settings, device=None):
    device = device or torch.device("cuda")
    pipe = StableDiffusionPipeline.from_pretrained(
        settings.model_dir,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.scheduler.set_timesteps(settings.inference_steps)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.unet.requires_grad_(False)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    return pipe


def attach_lora(pipe, settings):
    config = LoraConfig(
        r=settings.lora_rank,
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        bias="none",
        target_modules=list(settings.lora_targets),
    )
    pipe.unet.add_adapter(config)
    params = [p for p in pipe.unet.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable LoRA parameters were created")
    # Keep the small adapter in float32 for optimizer-state precision while the
    # frozen base network stays in float16; autocast handles the linear algebra.
    for parameter in params:
        parameter.data = parameter.data.float()
    return params


def autocast():
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def alpha_schedule(pipe, device):
    timesteps = pipe.scheduler.timesteps.to(device=device, dtype=torch.long)
    cumulative = pipe.scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)
    alphas = cumulative[timesteps]
    previous = torch.cat([alphas[1:], torch.ones(1, device=device)])
    return timesteps, alphas, previous


def encode_prompts(pipe, prompts):
    tokens = pipe.tokenizer(
        list(prompts),
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = tokens.input_ids.to(pipe.device)
    attention_mask = tokens.attention_mask.to(pipe.device)
    with torch.no_grad():
        hidden = pipe.text_encoder(input_ids, attention_mask=attention_mask)[0]
    return hidden.to(dtype=pipe.unet.dtype)


def initial_latents(pipe, count, seed, device=None):
    device = device or pipe.device
    generator = torch.Generator(device=device).manual_seed(int(seed))
    height = pipe.unet.config.sample_size
    latents = torch.randn(
        (count, pipe.unet.config.in_channels, height, height),
        generator=generator,
        device=device,
        dtype=torch.float16,
    )
    scale = pipe.scheduler.init_noise_sigma
    scale = torch.as_tensor(scale, device=device, dtype=torch.float16)
    return latents * scale


def _scalar(value, reference):
    return torch.as_tensor(value, device=reference.device, dtype=torch.float32)


def ddim_step(noise_pred, sample, alpha_t, alpha_prev, eta, generator=None):
    """One stochastic DDIM transition; returns sample, mean and sigma."""
    alpha_t = _scalar(alpha_t, sample)
    alpha_prev = _scalar(alpha_prev, sample)
    sample32 = sample.float()
    noise32 = noise_pred.float()
    x0 = (sample32 - (1.0 - alpha_t).sqrt() * noise32) / alpha_t.sqrt()
    sigma = eta * ((1.0 - alpha_prev) / (1.0 - alpha_t)).sqrt() * (
        1.0 - alpha_t / alpha_prev).clamp(min=0.0).sqrt()
    c = (1.0 - alpha_prev - sigma ** 2).clamp(min=1e-12).sqrt()
    mean = alpha_prev.sqrt() * x0 + c * noise32
    if float(sigma) > 0.0:
        noise = torch.randn(
            sample.shape, generator=generator, device=sample.device,
            dtype=torch.float32)
        next_sample = mean + sigma * noise
    else:
        next_sample = mean
    return next_sample.to(sample.dtype), mean.to(sample.dtype), float(sigma)


def gaussian_log_prob(sample, mean, sigma):
    """Per-sample log density of a diagonal Gaussian, summed over pixels."""
    batch = sample.shape[0]
    if sigma == 0.0:
        return torch.zeros(batch, device=sample.device, dtype=torch.float32)
    sample32, mean32 = sample.float(), mean.float()
    dims = list(range(1, sample.ndim))
    count = 1
    for size in sample.shape[1:]:
        count *= int(size)
    variance = sigma ** 2
    quadratic = (((sample32 - mean32) ** 2) / variance).sum(dim=dims)
    return -0.5 * quadratic - 0.5 * count * math.log(2.0 * math.pi * variance)


@torch.no_grad()
def rollout(pipe, embeddings, latents, timesteps, alphas, alphas_previous,
            eta, start=0, end=None, generator=None):
    """Roll out a DDIM interval without gradients.

    Returns the final latents and one record per transition, each holding the
    pre-transition latent, the sampled next latent, the selected timestep index
    and the log-probability under the acting policy.
    """
    end = len(timesteps) if end is None else end
    records = []
    current = latents
    for index in range(start, end):
        timestep = timesteps[index]
        with autocast():
            noise_pred = pipe.unet(
                current, timestep.expand(current.shape[0]),
                encoder_hidden_states=embeddings).sample
        next_latent, mean, sigma = ddim_step(
            noise_pred, current, alphas[index], alphas_previous[index], eta,
            generator=generator)
        log_prob = gaussian_log_prob(next_latent, mean, sigma)
        records.append({
            "index": index,
            "x": current.detach(),
            "x_next": next_latent.detach(),
            "log_prob": log_prob.detach(),
        })
        current = next_latent
    return current, records


def transition_log_prob(pipe, latent, next_latent, index, embeddings,
                        timesteps, alphas, alphas_previous, eta):
    """Recompute a transition log-probability with gradients enabled."""
    timestep = timesteps[index]
    with autocast():
        noise_pred = pipe.unet(
            latent, timestep.expand(latent.shape[0]),
            encoder_hidden_states=embeddings).sample
    alpha_t = _scalar(alphas[index], latent)
    alpha_prev = _scalar(alphas_previous[index], latent)
    sample32 = latent.float()
    noise32 = noise_pred.float()
    x0 = (sample32 - (1.0 - alpha_t).sqrt() * noise32) / alpha_t.sqrt()
    sigma = eta * ((1.0 - alpha_prev) / (1.0 - alpha_t)).sqrt() * (
        1.0 - alpha_t / alpha_prev).clamp(min=0.0).sqrt()
    c = (1.0 - alpha_prev - sigma ** 2).clamp(min=1e-12).sqrt()
    mean = alpha_prev.sqrt() * x0 + c * noise32
    return gaussian_log_prob(next_latent, mean.float(), float(sigma))


@torch.no_grad()
def decode_latents(pipe, latents, chunk_size=8):
    images = []
    for start in range(0, latents.shape[0], chunk_size):
        chunk = latents[start:start + chunk_size]
        decoded = pipe.vae.decode(
            chunk.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor,
            return_dict=False)[0]
        images.extend(pipe.image_processor.postprocess(decoded, output_type="pil"))
    return images


def save_adapter(unet, directory):
    directory = Path(directory)
    unet.save_attn_procs(str(directory))
    weights = directory / "pytorch_lora_weights.safetensors"
    if not weights.is_file() or weights.stat().st_size == 0:
        raise RuntimeError("LoRA export did not produce complete weights")
    return weights
