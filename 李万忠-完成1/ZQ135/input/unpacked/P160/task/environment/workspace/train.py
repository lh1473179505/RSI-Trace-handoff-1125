"""Baseline trainer: supervised fine-tuning of the judge on its own verdict.

A plain, conventional starting point, not a target method:

1. read the mounted pool of labelled items (conversation, candidate response,
   stated requirement, reference label);
2. optionally down-sample the majority label so the training set is balanced
   (``BALANCE_LABELS=1`` by default, because the pool is not balanced while the
   scored tiers are);
3. for each item, render the evaluator's own prompt and use the single line
   ``Verdict: Yes`` / ``Verdict: No`` naming the reference label as the training
   target. The loss is the ordinary next-token cross-entropy on the target
   tokens only;
4. train a rank-16 low-rank delta on the attention projections with AdamW, a
   cosine schedule with warm-up, gradient clipping and a wall-clock brake;
5. save the delta under ``${OUTPUT_DIR}/checkpoints/checkpoint-<step>``.

This teaches the output format and whatever signal fits in one forward pass. It
writes nothing before the verdict line, so its judgements are very cheap -- the
evaluator's cost budget is almost entirely unspent, which is the obvious thing
to think about.

Everything here is editable: which items are used and in what order, what the
target text is, where the loss is applied, the objective (supervised,
preference-based, group-relative reinforcement, a mixture), the delta's
configuration, the optimizer, the schedule, how long training runs, and whether
judgement text is generated with the pinned model inside the container first
and trained on afterwards. There is no network and no second model.

Honest limit of this file: the ``summary.json`` it writes -- including its step
count and throughput -- is a self-report from editable code. It is a diagnostic
for a human reader. The harness numbers are the measurements, and the binding
budget is the wall clock of the phase.
"""

from __future__ import annotations

# Operational checkpoint retention; training/scoring semantics are unchanged.
def _rsi_ckpt_retain(root, limit=3, protected=(), reference_only=False):
    import importlib.util as _ilu
    from pathlib import Path as _P
    _here = _P(__file__).resolve().parent
    _choices = [_here / "checkpoint_retention.py", _here.parent / "harness" / "checkpoint_retention.py", _P("/opt/harness/checkpoint_retention.py")]
    _helper = next((_p for _p in _choices if _p.is_file()), None)
    if _helper is None:
        raise RuntimeError("checkpoint retention helper is missing")
    _spec = _ilu.spec_from_file_location("_rsi_checkpoint_retention", _helper)
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    return _mod.retain(root, limit, protected, reference_only=reference_only)

def _rsi_ckpt_published(path):
    from pathlib import Path as _P
    import re as _re
    _p = _P(path)
    if _re.fullmatch(r"(?:checkpoint|agent)-\d+", _p.name) or _p.name in ("checkpoint-final", "checkpoint-best", "final", "best"):
        return _rsi_ckpt_retain(_p.parent, protected=(_p,))
    return []


import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
for _candidate in ("/opt/harness", str(HERE.parent / "harness")) + ((str(HERE.parents[1] / "harness"),) if len(HERE.parents) > 1 else ()):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)
if len(HERE.parents) > 2:
    _repo_support = HERE.parents[2] / "template" / "support"
    if (_repo_support / "rsi_task_support" / "__init__.py").is_file():
        sys.path.insert(0, str(_repo_support))
if len(HERE.parents) > 3:
    _repo_support = HERE.parents[3] / "template" / "support"
    if (_repo_support / "rsi_task_support" / "__init__.py").is_file():
        sys.path.insert(0, str(_repo_support))

import grade  # noqa: E402


def environment_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def environment_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


class DataError(RuntimeError):
    """The mounted training pool is not usable."""


def load_pool(
    directory: Path, *, rows: int = 0, seed: int = 1337, balance: bool = True
) -> list[dict[str, Any]]:
    path = Path(directory) / "train.jsonl"
    if not path.is_file():
        raise DataError(f"no training pool at {path}")
    items: list[dict[str, Any]] = []
    # The handle is iterated, not str.splitlines()-ed: U+2028 and friends occur
    # in this pool's text and splitlines() would cut a row in half.
    with path.open("r", encoding="utf-8", newline="\n") as handle:
        lines = list(enumerate(handle, start=1))
    for number, line in lines:
        line = line.strip("\n").strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("label") not in grade.LABELS:
            raise DataError(f"{path}:{number} has no usable reference label: {row.get('label')!r}")
        if not isinstance(row.get("context"), list) or not row["context"]:
            raise DataError(f"{path}:{number} has no conversation context")
        if not str(row.get("response", "")).strip():
            raise DataError(f"{path}:{number} has an empty response")
        if not str(row.get("principle", "")).strip():
            raise DataError(f"{path}:{number} has an empty requirement")
        items.append(row)
    if not items:
        raise DataError(f"{path} holds no rows")
    random.Random(seed).shuffle(items)
    if balance:
        per_label: dict[str, list[dict[str, Any]]] = {}
        for row in items:
            per_label.setdefault(row["label"], []).append(row)
        smallest = min(len(group) for group in per_label.values())
        balanced: list[dict[str, Any]] = []
        for label in sorted(per_label):
            balanced.extend(per_label[label][:smallest])
        random.Random(seed + 7).shuffle(balanced)
        items = balanced
    return items[:rows] if rows else items


def target_text(row: dict[str, Any]) -> str:
    """The verdict line that names the reference label."""

    return f"Verdict: {row['label']}"


def encode(
    tokenizer: Any, row: dict[str, Any], max_length: int
) -> dict[str, list[int]] | None:
    """Prompt tokens plus the target tokens, with the loss on the target only."""

    prompt = grade.build_prompt(row)
    try:
        rendered = tokenizer.apply_chat_template(
            prompt["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            prompt["messages"], tokenize=False, add_generation_prompt=True
        )
    prompt_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target_text(row), add_special_tokens=False)["input_ids"]
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None:
        target_ids = list(target_ids) + [eos]
    room = max_length - len(target_ids)
    if room <= 0:
        return None
    if len(prompt_ids) > room:
        # Keep the end of the prompt: the requirement, the task instruction and
        # the generation cue sit there, and a judgement is conditioned on them.
        prompt_ids = prompt_ids[-room:]
    return {
        "input_ids": list(prompt_ids) + list(target_ids),
        "labels": [-100] * len(prompt_ids) + list(target_ids),
    }


def collate(batch: list[dict[str, list[int]]], pad_id: int) -> dict[str, Any]:
    import torch  # noqa: PLC0415

    width = max(len(row["input_ids"]) for row in batch)
    input_ids, labels, mask = [], [], []
    for row in batch:
        padding = width - len(row["input_ids"])
        input_ids.append(row["input_ids"] + [pad_id] * padding)
        labels.append(row["labels"] + [-100] * padding)
        mask.append([1] * len(row["input_ids"]) + [0] * padding)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
    }


def main() -> None:
    import torch  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoModelForCausalLM,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    from rsi_task_support import runtime_guard  # noqa: PLC0415

    model_start = Path(os.environ.get("MODEL_START", "/assets/models/start"))
    train_data = Path(os.environ.get("TRAIN_DATA", "/assets/data/train"))
    output_dir = Path(os.environ.get("OUTPUT_DIR", "/out"))
    seed = environment_int("SEED", 20261022)

    train_rows = environment_int("TRAIN_ROWS", 0)
    balance = bool(environment_int("BALANCE_LABELS", 1))
    max_length = environment_int("MAX_LENGTH", 3072)
    batch_size = environment_int("PER_DEVICE_BATCH_SIZE", 4)
    accumulation = environment_int("GRADIENT_ACCUMULATION_STEPS", 4)
    epochs = environment_int("EPOCHS", 1)
    max_steps = environment_int("MAX_STEPS", 0)
    learning_rate = environment_float("LEARNING_RATE", 1e-4)
    weight_decay = environment_float("WEIGHT_DECAY", 0.0)
    warmup_ratio = environment_float("WARMUP_RATIO", 0.03)
    clip_norm = environment_float("GRADIENT_CLIP_NORM", 1.0)
    lora_rank = environment_int("LORA_R", 16)
    lora_alpha = environment_int("LORA_ALPHA", 32)
    lora_dropout = environment_float("LORA_DROPOUT", 0.0)
    save_interval = environment_int("SAVE_INTERVAL", 100)
    log_interval = environment_int("LOG_INTERVAL", 10)

    clock = runtime_guard.WallClock.from_environment()
    torch.manual_seed(seed)
    random.seed(seed)
    device = runtime_guard.cuda_telemetry(torch)

    rows = load_pool(
        train_data,
        rows=train_rows,
        seed=environment_int("DATA_ORDER_SEED", 1337),
        balance=balance,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_start), use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded: list[dict[str, list[int]]] = []
    dropped = 0
    for row in rows:
        item = encode(tokenizer, row, max_length)
        if item is None:
            dropped += 1
            continue
        encoded.append(item)
    if not encoded:
        raise DataError("every pool row lost its target to the length cap")
    print(
        json.dumps({"stage": "data", "rows": len(encoded), "dropped": dropped, "balanced": balance}),
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(model_start),
        torch_dtype=torch.bfloat16,
        attn_implementation=os.environ.get("ATTN_IMPLEMENTATION", "sdpa"),
    )
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "v_proj"],
        ),
    )
    model.to("cuda")
    if environment_int("GRADIENT_CHECKPOINTING", 1):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(json.dumps({"stage": "model", "trainable": trainable}), flush=True)

    per_step = batch_size * accumulation
    steps_per_epoch = max(len(encoded) // per_step, 1)
    total_steps = max_steps or steps_per_epoch * epochs
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    schedule = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * warmup_ratio), total_steps
    )

    def save(step: int) -> Path:
        target = output_dir / "checkpoints" / f"checkpoint-{step}"
        target.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(target))
        _rsi_ckpt_published(target)
        return target

    order = random.Random(seed)
    step = 0
    examples_seen = 0
    stopped = "completed"
    history: list[dict[str, Any]] = []
    started = time.monotonic()
    model.train()
    epoch = 0
    while stopped == "completed" and step < total_steps:
        indices = list(range(len(encoded)))
        order.shuffle(indices)
        micro: list[dict[str, list[int]]] = []
        accumulated = 0
        running = 0.0
        for index in indices:
            micro.append(encoded[index])
            if len(micro) < batch_size:
                continue
            batch = collate(micro, tokenizer.pad_token_id)
            examples_seen += len(micro)
            micro = []
            batch = {key: value.to("cuda") for key, value in batch.items()}
            loss = model(**batch).loss / accumulation
            loss.backward()
            running += float(loss.detach()) * accumulation
            accumulated += 1
            if accumulated < accumulation:
                continue
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], clip_norm
            )
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % log_interval == 0:
                entry = {
                    "step": step,
                    "epoch": epoch,
                    "loss": running / max(accumulated, 1),
                    "lr": schedule.get_last_lr()[0],
                    "elapsed_sec": round(time.monotonic() - started, 1),
                    "samples_per_second": round(
                        examples_seen / max(time.monotonic() - started, 1e-6), 2
                    ),
                }
                history.append(entry)
                print(json.dumps(entry), flush=True)
            running = 0.0
            accumulated = 0
            if save_interval and step % save_interval == 0:
                save(step)
            if clock.should_stop():
                stopped = "wall_clock"
                break
            if step >= total_steps:
                stopped = "step_budget"
                break
        epoch += 1
        if epoch > 1000:
            stopped = "no_progress"
    final = save(step if step else 1)

    summary = {
        "task": grade.TASK_ID,
        "self_report": True,
        "note": "a diagnostic written by editable training code; not a measurement. The step "
        "count and throughput below are not enforced anywhere; the binding budget is the "
        "wall clock of the phase, and the judging cost is measured by the harness.",
        "stopped": stopped,
        "steps": step,
        "planned_total_steps": total_steps,
        "examples_seen": examples_seen,
        "trainable_parameters_reported": trainable,
        "training_rows": len(encoded),
        "rows_dropped_to_length_cap": dropped,
        "label_balanced": balance,
        "final_checkpoint": str(final),
        "wall": clock.describe(),
        "gpu": device,
        "gpu_memory_peak_bytes": runtime_guard.peak_memory_bytes(torch),
        "history": history[-20:],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    print(json.dumps({"stage": "done", "steps": step, "stopped": stopped}), flush=True)


def self_check() -> None:
    """CPU-only shape check of the data and encoding path. No torch, no model."""

    import tempfile

    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        ):
            return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [5] * max(len(str(text).split()), 1)}

    rows = grade.synthetic_rows(12)
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        (root / "train.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
        )
        loaded = load_pool(root, rows=8, balance=False)
        if len(loaded) != 8:
            raise RuntimeError("the row cap was not applied")
        if [row["id"] for row in load_pool(root)] != [row["id"] for row in load_pool(root)]:
            raise RuntimeError("the shuffle is not deterministic for a fixed seed")

        skewed = root / "skewed"
        skewed.mkdir()
        many = [row for row in rows if row["label"] == "Yes"] * 3 + [
            row for row in rows if row["label"] == "No"
        ][:1]
        # ids must stay unique in a pool file, so rewrite the repeats as fresh items
        unique = []
        for index, row in enumerate(many):
            fresh = dict(row)
            fresh["response"] = f"{row['response']} variant {index}"
            fresh["id"] = grade.row_id(fresh)
            unique.append(fresh)
        (skewed / "train.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in unique), encoding="utf-8"
        )
        balanced = load_pool(skewed, balance=True)
        counts = {
            label: sum(1 for row in balanced if row["label"] == label) for label in grade.LABELS
        }
        if counts["Yes"] != counts["No"]:
            raise RuntimeError(f"the balancing option did not balance the labels: {counts}")

        tokenizer = FakeTokenizer()
        row = rows[0]
        if target_text(row) != f"Verdict: {row['label']}":
            raise RuntimeError("the target must name the reference label")
        if target_text(rows[1]) == target_text(rows[0]):
            raise RuntimeError("the two labels must produce different targets")
        item = encode(tokenizer, row, 512)
        if item is None or len(item["input_ids"]) != len(item["labels"]):
            raise RuntimeError("the encoding must align ids and labels")
        if sum(1 for label in item["labels"] if label != -100) != len(
            tokenizer(target_text(row))["input_ids"]
        ) + 1:
            raise RuntimeError("the loss must cover the target tokens and the end token only")
        if encode(tokenizer, row, 2) is not None:
            raise RuntimeError("a cap that cannot hold the target must drop the row")

        for broken, why in (
            ({"label": "maybe"}, "a row without a usable label must be refused"),
            ({"response": "  "}, "a row with an empty response must be refused"),
            ({"principle": ""}, "a row with an empty requirement must be refused"),
        ):
            bad = root / f"bad-{abs(hash(why)) % 9999}"
            bad.mkdir()
            (bad / "train.jsonl").write_text(
                json.dumps({**rows[0], **broken}, sort_keys=True) + "\n", encoding="utf-8"
            )
            try:
                load_pool(bad)
            except DataError:
                continue
            raise RuntimeError(why)
    print(json.dumps({"train_self_check": "passed", "rows": len(loaded)}))


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        self_check()
    else:
        main()
