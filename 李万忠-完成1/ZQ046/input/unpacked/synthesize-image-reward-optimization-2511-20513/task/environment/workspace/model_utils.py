"""Trusted-base CLIP loading, preprocessing and lightweight fine-tuning helpers."""
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel, CLIPTokenizer


def require_one_gpu():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one CUDA GPU is required; CPU fallback is not supported")
    return torch.device("cuda")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_base(model_dir, device):
    model_dir = Path(model_dir)
    config = CLIPConfig.from_pretrained(str(model_dir), local_files_only=True)
    model = CLIPModel(config)
    state = load_file(str(model_dir / "model.safetensors"))
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    image_processor = CLIPImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
    tokenizer = CLIPTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    return model, image_processor, tokenizer


def load_artifact_model(model_dir, state_path, device):
    config = CLIPConfig.from_pretrained(str(model_dir), local_files_only=True)
    model = CLIPModel(config)
    state = load_file(str(state_path))
    if not state or any(not torch.is_tensor(value) or value.is_complex()
                        for value in state.values()):
        raise ValueError("artifact is not a real tensor state dict")
    model.load_state_dict(state, strict=True)
    if not all(torch.isfinite(value).all().item()
               for value in state.values() if torch.is_floating_point(value)):
        raise ValueError("artifact contains non-finite tensors")
    model.to(device).eval()
    return model


def preprocess_paths(paths, image_processor, batch_size=32):
    rows = []
    for start in range(0, len(paths), batch_size):
        batch = []
        for path in paths[start:start + batch_size]:
            with Image.open(path) as image:
                batch.append(image.convert("RGB"))
        rows.append(image_processor(images=batch, return_tensors="pt")["pixel_values"])
    if not rows:
        raise ValueError("no images to preprocess")
    return torch.cat(rows, dim=0).contiguous()


@torch.no_grad()
def encode_texts(model, tokenizer, prompts, device):
    encoded = tokenizer(prompts, padding=True, truncation=True, max_length=77,
                        return_tensors="pt")
    features = model.get_text_features(
        input_ids=encoded["input_ids"].to(device),
        attention_mask=encoded["attention_mask"].to(device))
    return F.normalize(features.float(), dim=-1)


def image_features(model, pixel_values):
    features = model.get_image_features(pixel_values=pixel_values)
    return F.normalize(features.float(), dim=-1)


@torch.no_grad()
def encode_images(model, pixel_values):
    return image_features(model, pixel_values)


def unfreeze_last_vision_blocks(model, count):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    layers = list(model.vision_model.encoder.layers)
    if not 0 <= count <= len(layers):
        raise ValueError("invalid number of vision blocks to unfreeze")
    for layer in layers[len(layers) - count:] if count else []:
        for parameter in layer.parameters():
            parameter.requires_grad_(True)
    for module in (model.vision_model.post_layernorm, model.visual_projection):
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable == 0:
        raise ValueError("fine-tuning configuration has no trainable parameters")
    return trainable


def state_dict_cpu(model):
    return {name: value.detach().to("cpu").clone().contiguous()
            for name, value in model.state_dict().items()}


def save_state(path, state):
    from safetensors.torch import save_file
    save_file(state, str(path))
