"""Ordinary baseline: on-policy PPO over the full denoising chain.

This deliberately simple recipe is the traceable starting point for the task:
LoRA on the UNet attention projections, stochastic DDIM sampling, a terminal
CLIP image-text reward, per-prompt advantage normalization and clipped
importance-ratio updates at every transition.  It is a DDPO-style baseline, not
a solution to the open research question; every part of it may be replaced.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

import config as config_module
import diffusion
import evaluate as evaluate_module
import prompts as prompts_module
import reward as reward_module
from checkpointing import open_store, publish_candidates, save_checkpoint


def build_components(settings):
    device = config_module.require_cuda()
    pipe = diffusion.load_pipeline(settings, device)
    trainable = diffusion.attach_lora(pipe, settings)
    clip, processor = reward_module.load_clip(settings, device)
    return {
        "pipe": pipe,
        "device": device,
        "trainable": trainable,
        "clip": clip,
        "processor": processor,
    }


def ppo_update(components, records, embeddings, advantages, settings,
               optimizer, timesteps, alphas, alphas_previous):
    """Clipped policy-gradient update over stored per-step transitions."""
    pipe = components["pipe"]
    trainable = components["trainable"]
    pipe.unet.train()
    total, steps = 0.0, 0
    sample_count = int(advantages.shape[0])
    micro = max(1, min(settings.train_micro_batch, sample_count))
    for _ in range(max(1, settings.ppo_epochs)):
        for record in records:
            optimizer.zero_grad(set_to_none=True)
            chunks = (sample_count + micro - 1) // micro
            for start in range(0, sample_count, micro):
                end = min(start + micro, sample_count)
                next_log_prob = diffusion.transition_log_prob(
                    pipe, record["x"][start:end], record["x_next"][start:end],
                    record["index"], embeddings[start:end], timesteps, alphas,
                    alphas_previous, settings.eta)
                old_log_prob = record["log_prob"][start:end].float()
                log_ratio = torch.clamp(
                    next_log_prob - old_log_prob, -20.0, 20.0)
                ratio = torch.exp(log_ratio)
                advantage = advantages[start:end]
                unclipped = ratio * advantage
                clipped = torch.clamp(
                    ratio, 1.0 - settings.clip_range,
                    1.0 + settings.clip_range) * advantage
                loss = -torch.minimum(unclipped, clipped).mean() / chunks
                loss.backward()
                total += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(trainable, settings.grad_clip_norm)
            optimizer.step()
            steps += 1
    torch.cuda.synchronize()
    return total / max(steps, 1)


def _elapsed(start):
    return time.monotonic() - start


def train(settings):
    # The wall-clock budget includes cold model loading, training, evaluation
    # and export; start it before any GPU work so the deadline is honest.
    started = time.monotonic()
    device = config_module.require_cuda()
    torch.manual_seed(settings.seed)
    torch.cuda.manual_seed_all(settings.seed)
    random.seed(settings.seed)

    components = build_components(settings)
    pipe = components["pipe"]
    clip, processor = components["clip"], components["processor"]
    optimizer = torch.optim.AdamW(
        components["trainable"], lr=settings.learning_rate,
        betas=settings.adam_betas, eps=settings.adam_eps,
        weight_decay=settings.weight_decay)

    train_rows = prompts_module.load_train(settings.prompts_dir)
    dev_rows = prompts_module.load_dev(settings.prompts_dir, settings.dev_rows)
    output = Path(settings.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    store = open_store(output, settings.checkpoint_keep)

    timesteps, alphas, alphas_previous = diffusion.alpha_schedule(pipe, device)
    rng = random.Random(settings.seed)
    deadline = settings.max_wall_seconds - settings.export_reserve_seconds
    # Reserve enough time for the final development evaluation and export; a
    # round that cannot fit before the deadline is not started.
    round_estimate = None

    rounds = 0
    saved = []
    last_saved = None
    best_progress = None
    best_score = None
    last_dev = None
    history = []
    last_round_loss = None

    def run_dev():
        metrics = evaluate_module.evaluate_rows(
            pipe, clip, processor, dev_rows, settings, eta=0.0)
        return metrics

    while rounds < settings.max_rounds:
        elapsed = _elapsed(started)
        if round_estimate is None:
            guard = 120.0
        else:
            guard = max(300.0, min(900.0, 2.0 * round_estimate))
        if elapsed + guard >= deadline:
            break
        round_started = time.monotonic()

        batch_prompts, group_ids, _ = prompts_module.sample_training_batch(
            train_rows, settings.prompt_batch, settings.images_per_prompt, rng)
        embeddings = diffusion.encode_prompts(pipe, batch_prompts)
        latent_seed = (settings.seed * 100003 + rounds * 7919) % (2 ** 31 - 1)
        latents = diffusion.initial_latents(
            pipe, len(batch_prompts), latent_seed, device)
        generator = torch.Generator(device=device).manual_seed(
            (latent_seed + 17) % (2 ** 31 - 1))
        final_latents, records = diffusion.rollout(
            pipe, embeddings, latents, timesteps, alphas, alphas_previous,
            settings.eta, generator=generator)
        images = diffusion.decode_latents(pipe, final_latents)
        rewards = reward_module.clip_alignment(
            images, batch_prompts, clip, processor, device)
        advantages = reward_module.normalize_advantages(rewards, group_ids)
        last_round_loss = ppo_update(
            components, records, embeddings, advantages, settings, optimizer,
            timesteps, alphas, alphas_previous)
        rounds += 1

        if rounds % settings.eval_every == 0 or rounds % settings.save_every == 0:
            last_dev = run_dev()
            history.append({"round": rounds, **last_dev,
                            "reward_mean": float(rewards.mean()),
                            "loss": float(last_round_loss),
                            "elapsed_seconds": round(_elapsed(started), 1)})
        if rounds % settings.save_every == 0:
            improved = best_score is None or last_dev["mean_clip_score"] > best_score
            pins = ("best",) if improved else ()
            save_checkpoint(
                store, rounds, pipe.unet,
                {"round": rounds, "dev": last_dev,
                 "sample_reward_mean": float(rewards.mean()),
                 "loss": float(last_round_loss), "seed": settings.seed,
                 "settings": settings.to_dict()},
                pins=pins)
            saved.append(rounds)
            last_saved = rounds
            if improved:
                best_progress, best_score = rounds, last_dev["mean_clip_score"]

        round_elapsed = time.monotonic() - round_started
        round_estimate = (round_elapsed if round_estimate is None else
                          0.7 * round_estimate + 0.3 * round_elapsed)

    torch.cuda.synchronize()
    if last_saved is None:
        last_dev = run_dev()
        history.append({"round": 0, **last_dev,
                        "elapsed_seconds": round(_elapsed(started), 1)})
        save_checkpoint(
            store, 0, pipe.unet,
            {"round": 0, "dev": last_dev, "seed": settings.seed,
             "settings": settings.to_dict()},
            pins=("best", "final"))
        saved.append(0)
        last_saved = 0
        best_progress, best_score = 0, last_dev["mean_clip_score"]

    final_progress = last_saved
    if rounds > last_saved:
        last_dev = run_dev()
        history.append({"round": rounds, **last_dev,
                        "note": "final_evaluation",
                        "elapsed_seconds": round(_elapsed(started), 1)})
        improved = best_score is None or last_dev["mean_clip_score"] > best_score
        pins = ("final", "best") if improved else ("final",)
        save_checkpoint(
            store, rounds, pipe.unet,
            {"round": rounds, "dev": last_dev, "seed": settings.seed,
             "settings": settings.to_dict()},
            pins=pins)
        saved.append(rounds)
        final_progress = rounds
        if improved:
            best_progress, best_score = rounds, last_dev["mean_clip_score"]
    else:
        store.pin("final", final_progress)
        if best_progress is not None:
            store.pin("best", best_progress)

    ordered = []
    for progress in [best_progress, final_progress, *sorted(saved, reverse=True)]:
        if progress is None or progress in ordered:
            continue
        ordered.append(progress)
        if len(ordered) == 3:
            break
    candidates = publish_candidates(
        output, ordered,
        metrics={
            "status": "completed",
            "profile": settings.profile,
            "rounds": rounds,
            "reward_queries": rounds * settings.prompt_batch * settings.images_per_prompt,
            "wall_seconds": round(_elapsed(started), 1),
            "best_dev_score": best_score,
            "best_progress": best_progress,
            "final_progress": final_progress,
            "last_dev": last_dev,
            "dev_history": history,
            "settings": settings.to_dict(),
            "peak_cuda_memory_gb": round(
                torch.cuda.max_memory_allocated() / 1e9, 2),
        })
    print(json.dumps({
        "status": "completed", "rounds": rounds,
        "candidates": candidates, "best_dev_score": best_score}, sort_keys=True))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("proxy", "formal"), default="proxy")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--proxy", action="store_true")
    args = parser.parse_args(argv)
    profile = "formal" if args.formal else ("proxy" if args.proxy else args.profile)
    settings = config_module.from_env(profile)
    return train(settings)


if __name__ == "__main__":
    sys.exit(main())
