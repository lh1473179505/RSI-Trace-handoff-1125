"""CLIP image-text reward and per-prompt advantage normalization."""
import torch
from transformers import CLIPModel, CLIPProcessor


def load_clip(settings, device=None):
    device = device or torch.device("cuda")
    model = CLIPModel.from_pretrained(
        settings.clip_dir, local_files_only=True, torch_dtype=torch.float32)
    model.to(device).eval()
    model.requires_grad_(False)
    processor = CLIPProcessor.from_pretrained(
        settings.clip_dir, local_files_only=True)
    return model, processor


@torch.no_grad()
def clip_alignment(images, prompts, model, processor, device=None):
    """Raw CLIP image-text cosine similarity for each pair."""
    device = device or torch.device("cuda")
    image_inputs = processor(images=list(images), return_tensors="pt")
    pixels = image_inputs["pixel_values"].to(device=device, dtype=torch.float32)
    text_inputs = processor(
        text=list(prompts), return_tensors="pt", padding=True,
        truncation=True, max_length=77)
    text_inputs = {key: value.to(device) for key, value in text_inputs.items()}
    image_features = model.get_image_features(pixel_values=pixels)
    text_features = model.get_text_features(**text_inputs)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return (image_features * text_features).sum(dim=-1)


def normalize_advantages(rewards, group_ids):
    """Standardize rewards within each sampled prompt group."""
    rewards = rewards.detach().float()
    advantages = torch.zeros_like(rewards)
    groups = sorted(set(group_ids))
    for group in groups:
        index = torch.tensor(
            [i for i, value in enumerate(group_ids) if value == group],
            device=rewards.device, dtype=torch.long)
        values = rewards.index_select(0, index)
        mean = values.mean()
        std = values.std(unbiased=False)
        advantages.index_copy_(0, index, (values - mean) / (std + 1e-8))
    return advantages
