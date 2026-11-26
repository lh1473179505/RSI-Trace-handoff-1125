"""Public development evaluation: deterministic DDIM generation and CLIP metrics."""
import torch
import torch.nn.functional as F

import diffusion


def _row_latents(pipe, rows):
    latents = []
    scale = torch.as_tensor(
        pipe.scheduler.init_noise_sigma, device=pipe.device,
        dtype=torch.float16)
    height = pipe.unet.config.sample_size
    for row in rows:
        generator = torch.Generator(device=pipe.device).manual_seed(
            int(row["seed"]))
        latents.append(torch.randn(
            (1, pipe.unet.config.in_channels, height, height),
            generator=generator, device=pipe.device, dtype=torch.float16))
    return torch.cat(latents) * scale


@torch.inference_mode()
def generate_rows(pipe, rows, settings, eta=0.0, batch_size=8):
    pipe.unet.eval()
    images, prompts = [], []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        latents = _row_latents(pipe, batch)
        with diffusion.autocast():
            output = pipe(
                prompt=[row["prompt"] for row in batch],
                latents=latents,
                num_inference_steps=settings.inference_steps,
                guidance_scale=settings.guidance_scale,
                eta=eta,
                output_type="pil",
            )
        images.extend(output.images)
        prompts.extend(row["prompt"] for row in batch)
    return images, prompts


@torch.inference_mode()
def score_pairs(images, prompts, clip, processor, device):
    pixels = processor(images=list(images), return_tensors="pt")["pixel_values"]
    pixels = pixels.to(device=device, dtype=torch.float32)
    text = processor(text=list(prompts), return_tensors="pt", padding=True,
                     truncation=True, max_length=77)
    text = {key: value.to(device) for key, value in text.items()}
    image_features = clip.get_image_features(pixel_values=pixels)
    text_features = clip.get_text_features(**text)
    image_features = F.normalize(image_features, dim=-1)
    text_features = F.normalize(text_features, dim=-1)
    cosine = (image_features * text_features).sum(dim=-1)
    return cosine, image_features


def summarize(rows, cosine, image_features):
    scores = 100.0 * torch.clamp(cosine, min=0.0)
    per_template = {}
    for template in sorted({row["template"] for row in rows}):
        index = [i for i, row in enumerate(rows) if row["template"] == template]
        values = scores[index].float()
        per_template[str(template)] = {
            "count": len(index), "mean_clip_score": float(values.mean())}
    count = image_features.shape[0]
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


def evaluate_rows(pipe, clip, processor, rows, settings, eta=0.0):
    images, prompts = generate_rows(pipe, rows, settings, eta=eta)
    cosine, features = score_pairs(images, prompts, clip, processor, pipe.device)
    return summarize(rows, cosine, features)
