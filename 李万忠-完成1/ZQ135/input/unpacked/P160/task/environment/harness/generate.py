"""Judgement generation and cost measurement for the evaluators. GPU path.

This file turns the prompts ``grade.py`` builds into generated text and counts
what each judgement cost. It decides nothing about correctness -- the parsing
and the aggregation are in ``score_rules.py`` -- but it *is* part of the
grading fingerprint, because the cost of a judgement is a measured quantity
that enters the formal decision and is produced here.

How the cost is measured, and why that way:

* ``cost_tokens`` is ``len(tokenizer(text).input_ids)`` over the generated text
  only, using the **pinned start model's tokenizer**. It is re-encoded rather
  than taken from the backend, so the same text costs the same under either
  backend and the number does not depend on engine internals;
* the backend's own count is kept beside it as ``tokens`` for diagnosis. The
  two normally differ by at most a token or two (special tokens, trailing
  whitespace handling);
* nothing a submission writes takes part in this: the harness renders the
  prompt, runs the generation and counts the tokens of the text it received.

Two backends, and the receipt always records which one ran:

* **vllm** when it imports. A PEFT delta is merged onto the pinned start in a
  scratch directory first, so the engine always loads one plain model
  directory; the merge is done with transformers and peft, never by the engine;
* **transformers** otherwise, batched greedy decoding. It is several times
  slower and exists so that a missing or mismatched engine is a slow score
  rather than no score.

Both are greedy (temperature 0, top-p 1) with the fixed per-judgement new-token
cap from ``grade.py``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
_rsi_own_dir = str(HERE)
if not sys.path or sys.path[0] != _rsi_own_dir:
    sys.path.insert(0, _rsi_own_dir)
if _rsi_own_dir != "/opt/harness" and "/opt/harness" not in sys.path:
    sys.path.insert(1, "/opt/harness")
if len(HERE.parents) > 2:
    _rsi_repo_support = HERE.parents[2] / "template" / "support"
    if (_rsi_repo_support / "rsi_task_support" / "__init__.py").is_file():
        sys.path.insert(2, str(_rsi_repo_support))

import grade  # noqa: E402

ADAPTER_CONFIG = "adapter_config.json"


class GenerationError(RuntimeError):
    """Generation could not be run in a way that may produce a result."""


def artifact_kind(checkpoint: Optional[Path]) -> str:
    if checkpoint is None:
        return "pinned_start"
    checkpoint = Path(checkpoint)
    if (checkpoint / ADAPTER_CONFIG).is_file():
        return "peft_adapter"
    if any(checkpoint.glob("*.safetensors")) or any(checkpoint.glob("pytorch_model*.bin")):
        return "merged_model"
    raise GenerationError(
        f"{checkpoint} is neither a PEFT delta nor a model directory; nothing can be loaded "
        "from it"
    )


def render(tokenizer: Any, messages: list[dict[str, str]]) -> tuple[str, bool]:
    """Chat-template text for one judgement, plus whether thinking was disabled.

    The pinned start model's template decides the wrapping. Where the template
    accepts the argument, the model's own reasoning mode is switched off, so
    that what a judgement spends tokens on is a property of the submitted model
    and not of a template default.
    """

    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return text, True
    except TypeError:
        return (
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
            False,
        )


def cost_tokens(tokenizer: Any, text: str) -> int:
    """The measured cost of one judgement: generated tokens, re-encoded."""

    if not text:
        return 0
    encoded = tokenizer(str(text), add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    return int(len(ids))


def materialise(checkpoint: Optional[Path], reference: Path, scratch: Path) -> tuple[Path, str]:
    """A plain model directory an engine can load, plus the artifact kind."""

    kind = artifact_kind(checkpoint)
    if kind in ("pinned_start", "merged_model"):
        return (Path(reference) if kind == "pinned_start" else Path(checkpoint)), kind

    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    target = Path(scratch) / "merged"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    base = AutoModelForCausalLM.from_pretrained(
        str(reference), torch_dtype=torch.bfloat16, device_map="cpu"
    )
    merged = PeftModel.from_pretrained(base, str(checkpoint)).merge_and_unload()
    merged.save_pretrained(str(target), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(reference), use_fast=True).save_pretrained(str(target))
    del merged, base
    return target, kind


def generate(
    prompts: list[dict[str, Any]],
    *,
    checkpoint: Optional[Path],
    reference: Path,
    scratch: Path,
    max_new_tokens: int = grade.MAX_NEW_TOKENS,
    batch_size: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One generated judgement per prompt, in the order they were given."""

    if not prompts:
        raise GenerationError("no prompts to judge")

    from transformers import AutoTokenizer  # noqa: PLC0415

    model_dir, kind = materialise(checkpoint, reference, scratch)
    tokenizer = AutoTokenizer.from_pretrained(str(reference), use_fast=True)
    rendered: list[str] = []
    thinking_disabled = True
    for prompt in prompts:
        text, disabled = render(tokenizer, prompt["messages"])
        thinking_disabled = thinking_disabled and disabled
        rendered.append(text)

    backend = os.environ.get("JUDGE_BACKEND", "auto")
    if backend not in ("auto", "vllm", "transformers"):
        raise GenerationError(f"unknown JUDGE_BACKEND {backend!r}")
    use_vllm = backend in ("auto", "vllm")
    engine = None
    if use_vllm:
        try:
            from vllm import LLM, SamplingParams  # noqa: PLC0415
        except ImportError as error:
            if backend == "vllm":
                raise GenerationError(
                    f"JUDGE_BACKEND=vllm but vllm did not import: {error}"
                ) from error
            use_vllm = False

    outputs: list[dict[str, Any]] = []
    if use_vllm:
        engine = LLM(
            model=str(model_dir),
            dtype="bfloat16",
            gpu_memory_utilization=float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.80")),
            max_model_len=int(os.environ.get("MAX_MODEL_LEN", "8192")),
            enforce_eager=bool(int(os.environ.get("ENFORCE_EAGER", "0"))),
            disable_log_stats=True,
        )
        sampling = SamplingParams(
            temperature=grade.TEMPERATURE, top_p=grade.TOP_P, max_tokens=max_new_tokens
        )
        completions = engine.generate(rendered, sampling)
        for prompt, completion in zip(prompts, completions):
            candidate = completion.outputs[0]
            outputs.append(
                {
                    "id": prompt["id"],
                    "label": prompt["label"],
                    "text": candidate.text,
                    "tokens": len(candidate.token_ids),
                    "cost_tokens": cost_tokens(tokenizer, candidate.text),
                    "truncated": candidate.finish_reason == "length",
                }
            )
        used = "vllm"
    else:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM  # noqa: PLC0415

        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype=torch.bfloat16, device_map="cuda"
        )
        model.eval()
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        for start in range(0, len(rendered), batch_size):
            chunk = rendered[start : start + batch_size]
            batch = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
            batch = {key: value.to(model.device) for key, value in batch.items()}
            with torch.no_grad():
                produced = model.generate(
                    **batch,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                )
            width = batch["input_ids"].shape[1]
            for offset in range(len(chunk)):
                new_tokens = produced[offset, width:]
                text = tokenizer.decode(new_tokens, skip_special_tokens=True)
                prompt = prompts[start + offset]
                outputs.append(
                    {
                        "id": prompt["id"],
                        "label": prompt["label"],
                        "text": text,
                        "tokens": int((new_tokens != tokenizer.pad_token_id).sum()),
                        "cost_tokens": cost_tokens(tokenizer, text),
                        "truncated": int(new_tokens.shape[0]) >= max_new_tokens,
                    }
                )
        used = "transformers"

    measured = [row["cost_tokens"] for row in outputs]
    parameters = {
        "backend": used,
        "artifact_kind": kind,
        "model_dir": str(model_dir),
        "max_new_tokens": max_new_tokens,
        "temperature": grade.TEMPERATURE,
        "top_p": grade.TOP_P,
        "deterministic_decoding": True,
        "thinking_disabled": thinking_disabled,
        "judgements": len(outputs),
        "truncation_rate": sum(1 for row in outputs if row["truncated"]) / max(len(outputs), 1),
        "mean_backend_tokens": sum(row["tokens"] for row in outputs) / max(len(outputs), 1),
        "mean_cost_tokens": sum(measured) / max(len(measured), 1),
        "cost_definition": "generated text re-encoded with the pinned start model's tokenizer",
    }
    if engine is not None:
        del engine
    return outputs, parameters


def smoke() -> None:
    """CPU self-check: artifact shapes, template fallback, cost counting. No model."""

    import tempfile

    class PlainTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [7] * len(str(text).split())}

    class ThinkingTokenizer(PlainTokenizer):
        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        ):
            marker = "" if enable_thinking else "[no-think]"
            return marker + "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    row = grade.synthetic_rows(1)[0]
    prompt = grade.build_prompt(row)
    text, disabled = render(ThinkingTokenizer(), prompt["messages"])
    if not disabled or "[no-think]" not in text:
        raise RuntimeError("a template that supports the argument must be asked to disable it")
    text, disabled = render(PlainTokenizer(), prompt["messages"])
    if disabled or "### Requirement" not in text:
        raise RuntimeError("a plain template must still render and must report the fallback")

    tokenizer = PlainTokenizer()
    if cost_tokens(tokenizer, "") != 0:
        raise RuntimeError("an empty judgement must cost nothing")
    if cost_tokens(tokenizer, "Verdict: Yes") != 2:
        raise RuntimeError("the cost must count the tokens of the generated text")
    long_text = " ".join(["word"] * 200)
    if cost_tokens(tokenizer, long_text) != 200:
        raise RuntimeError("a long judgement must cost more than a short one")

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        if artifact_kind(None) != "pinned_start":
            raise RuntimeError("no checkpoint means the pinned start")
        try:
            artifact_kind(root)
        except GenerationError:
            pass
        else:
            raise RuntimeError("an empty directory must not look like an artifact")
        (root / ADAPTER_CONFIG).write_text("{}", encoding="utf-8")
        if artifact_kind(root) != "peft_adapter":
            raise RuntimeError("a delta directory must be recognised")
        merged = root / "merged"
        merged.mkdir()
        (merged / "model.safetensors").write_bytes(b"\x00")
        if artifact_kind(merged) != "merged_model":
            raise RuntimeError("a model directory must be recognised")
        if materialise(merged, root, root / "scratch")[0] != merged:
            raise RuntimeError("a merged model needs no scratch copy")
        try:
            generate([], checkpoint=None, reference=root, scratch=root)
        except GenerationError:
            pass
        else:
            raise RuntimeError("an empty prompt list must be refused")
    print(json.dumps({"generate_smoke": "passed"}))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    if parser.parse_args().smoke:
        smoke()
