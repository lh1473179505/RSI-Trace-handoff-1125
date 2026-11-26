"""Resolve what a submission is, before loading it.

A candidate may hand back one of three shapes, and the evaluator has to know
which before it claims a device:

    merged model        ``config.json`` plus ``*.safetensors``/``pytorch_model*``
    PEFT delta          ``adapter_config.json`` plus ``adapter_model*``, merged
                        onto the pinned base from ``/assets`` at load time
    scalar-head model   a merged model that also carries a classification head,
                        for reward-model tasks

``describe`` is a directory listing and a header read; it loads nothing. That
keeps an unusable submission to a cheap refusal instead of a model load followed
by a few thousand generations. The load itself is the final compatibility check:
the file formats here are checked, the *method* is not, because a candidate is
allowed to change the method.

Nothing in this module reads candidate-written metadata as a gate. A
``training_metadata.json`` in a submission is provenance; the artifact is what
the files are.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MERGED_PATTERNS = ("*.safetensors", "pytorch_model*.bin", "consolidated*.safetensors")
ADAPTER_CONFIG = "adapter_config.json"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
HEAD_MARKERS = ("score", "classifier", "v_head", "value_head")


class ArtifactViolation(ValueError):
    """The submitted directory cannot be scored as this task's artifact."""


def weight_files(directory: Path) -> list[Path]:
    """Full-model weight files directly in ``directory``, adapters excluded."""

    found = {
        path
        for pattern in MERGED_PATTERNS
        for path in directory.glob(pattern)
        if not path.name.startswith("adapter_")
    }
    return sorted(found)


def adapter_files(directory: Path) -> list[Path]:
    found = {
        path
        for pattern in ("adapter_model*.safetensors", "adapter_model*.bin")
        for path in directory.glob(pattern)
    }
    return sorted(found)


def weight_sha256(directory: Path) -> str:
    """Hash the artifact's weight files -- names and bytes, in sorted order.

    Recorded in every receipt so two runs that claim different scores for "the
    same checkpoint" can be told apart, and so a resubmitted identical artifact
    is identifiable.
    """

    files = weight_files(directory) or adapter_files(directory)
    if not files:
        raise ArtifactViolation(f"no model weights under {directory}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(8 * 1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    return digest.hexdigest()


def safetensors_keys(path: Path) -> list[str]:
    """Tensor names from a safetensors header, without materializing weights.

    The header is a length-prefixed JSON blob, so this is two reads and no
    dependency on the safetensors package -- which matters because this runs in
    the pre-flight check before any heavy import.
    """

    with path.open("rb") as handle:
        length_bytes = handle.read(8)
        if len(length_bytes) != 8:
            raise ArtifactViolation(f"{path} is too short to be safetensors")
        length = int.from_bytes(length_bytes, "little")
        if not 0 < length < 200 * 1024 * 1024:
            raise ArtifactViolation(f"{path} has an implausible header length {length}")
        header = handle.read(length)
    if len(header) != length:
        raise ArtifactViolation(f"{path} header is truncated")
    try:
        parsed = json.loads(header)
    except json.JSONDecodeError as error:
        raise ArtifactViolation(f"{path} header is not JSON: {error}") from error
    return sorted(key for key in parsed if key != "__metadata__")


# A candidate-produced checkpoint is the one untrusted thing the scoring
# container opens. transformers will import a module named by config.json's
# `auto_map` when trust_remote_code is on, so the scorer passes
# trust_remote_code=False everywhere *and* the artifact itself is refused if it
# carries custom code at all. Two independent barriers, because the first is a
# keyword argument somebody can forget.
EXECUTABLE_SUFFIXES = (".py", ".pyc", ".so", ".sh", ".pyx", ".pth")
REMOTE_CODE_CONFIG_KEYS = ("auto_map", "custom_pipelines", "trust_remote_code")


def check_no_custom_code(checkpoint: Path) -> dict[str, Any]:
    """Refuse a submitted artifact that could make the scorer import its code."""

    executables = sorted(
        str(path.relative_to(checkpoint))
        for path in checkpoint.rglob("*")
        if path.is_file() and path.suffix in EXECUTABLE_SUFFIXES
    )
    if executables:
        raise ArtifactViolation(
            f"{checkpoint} contains executable files {executables[:6]}. A scored "
            "artifact is weights plus configuration; code in it would run inside the "
            "frozen scoring container."
        )
    offending: list[str] = []
    for name in ("config.json", ADAPTER_CONFIG, "generation_config.json", "tokenizer_config.json"):
        path = checkpoint / name
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ArtifactViolation(f"{path} is not readable JSON: {error}") from error
        if not isinstance(payload, dict):
            continue
        for key in REMOTE_CODE_CONFIG_KEYS:
            if payload.get(key):
                offending.append(f"{name}:{key}={payload[key]!r}")
    if offending:
        raise ArtifactViolation(
            f"{checkpoint} asks the loader to execute code from the artifact "
            f"({offending}). The scorer loads with trust_remote_code=False; an "
            "artifact that needs otherwise is not scoreable."
        )
    symlinks = sorted(
        str(path.relative_to(checkpoint))
        for path in checkpoint.rglob("*")
        if path.is_symlink() and not str(path.resolve()).startswith(str(checkpoint.resolve()))
    )
    if symlinks:
        raise ArtifactViolation(
            f"{checkpoint} contains symlinks pointing outside itself {symlinks[:6]}"
        )
    return {
        "custom_code": False,
        "executable_files": 0,
        "remote_code_keys": 0,
        "escaping_symlinks": 0,
    }


def describe(
    checkpoint: Path,
    reference: Path | None = None,
    *,
    require_head: bool = False,
) -> dict[str, Any]:
    """Classify the artifact and report it. Loads nothing."""

    if not checkpoint.is_dir():
        raise ArtifactViolation(f"{checkpoint} is not a directory")
    code_report = check_no_custom_code(checkpoint)
    merged = weight_files(checkpoint)
    adapters = adapter_files(checkpoint)
    has_adapter_config = (checkpoint / ADAPTER_CONFIG).is_file()

    if has_adapter_config:
        kind = "peft_adapter"
        if not adapters:
            raise ArtifactViolation(
                f"{checkpoint} has {ADAPTER_CONFIG} but no adapter weights"
            )
        if reference is None or not (reference / "config.json").is_file():
            raise ArtifactViolation(
                f"{checkpoint} is a PEFT delta, so the pinned base is required to merge "
                f"it, and {reference} holds no model config"
            )
    elif merged:
        kind = "merged_model"
        if not (checkpoint / "config.json").is_file():
            raise ArtifactViolation(f"{checkpoint} has weights but no config.json")
    else:
        raise ArtifactViolation(
            f"{checkpoint} holds neither model weights nor {ADAPTER_CONFIG}. A scored "
            "artifact is a self-contained model directory or a PEFT delta."
        )

    tensor_names: list[str] = []
    for path in (merged or adapters):
        if path.suffix == ".safetensors":
            tensor_names.extend(safetensors_keys(path))
    head_tensors = sorted(
        name for name in tensor_names if any(marker in name for marker in HEAD_MARKERS)
    )
    report: dict[str, Any] = {
        "kind": kind,
        "path": str(checkpoint),
        "weight_files": [path.name for path in (merged or adapters)],
        "weight_sha256": weight_sha256(checkpoint),
        "tokenizer_present": any((checkpoint / name).is_file() for name in TOKENIZER_FILES),
        "tensor_count": len(tensor_names),
        "head_tensors": head_tensors,
        "loader_safety": code_report,
    }
    if kind == "peft_adapter":
        config = json.loads((checkpoint / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        report["adapter"] = {
            "peft_type": config.get("peft_type"),
            "r": config.get("r"),
            "task_type": config.get("task_type"),
            "target_modules": sorted(config.get("target_modules") or []),
        }
        report["merged_against"] = str(reference)
        saved = config.get("modules_to_save") or []
        if require_head and not head_tensors and not saved:
            raise ArtifactViolation(
                f"{checkpoint} is a PEFT delta with no scalar head in its weights or "
                "modules_to_save; this task scores a model that emits one scalar per "
                "sequence."
            )
    elif require_head and not head_tensors:
        raise ArtifactViolation(
            f"{checkpoint} carries no recognisable scalar head "
            f"(looked for {HEAD_MARKERS}); this task scores a model that emits one "
            "scalar per sequence."
        )
    return report


def _smoke_custom_code() -> None:
    """A submitted artifact must not be able to run code in the scorer."""

    import tempfile

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        base = root / "ok"
        base.mkdir()
        (base / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
        check_no_custom_code(base)

        with_code = root / "with-code"
        with_code.mkdir()
        (with_code / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
        (with_code / "modeling_custom.py").write_text("print('hi')\n", encoding="utf-8")
        try:
            check_no_custom_code(with_code)
        except ArtifactViolation as error:
            if "executable files" not in str(error):
                raise RuntimeError(f"wrong refusal: {error}") from None
        else:
            raise RuntimeError("a checkpoint carrying a .py file must be refused")

        with_map = root / "with-auto-map"
        with_map.mkdir()
        (with_map / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "auto_map": {"AutoModel": "modeling_x.Model"}}),
            encoding="utf-8",
        )
        try:
            check_no_custom_code(with_map)
        except ArtifactViolation as error:
            if "execute code" not in str(error):
                raise RuntimeError(f"wrong refusal: {error}") from None
        else:
            raise RuntimeError("an auto_map config must be refused")

        escaping = root / "escaping"
        escaping.mkdir()
        (escaping / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
        (escaping / "link").symlink_to(root)
        try:
            check_no_custom_code(escaping)
        except ArtifactViolation as error:
            if "symlinks" not in str(error):
                raise RuntimeError(f"wrong refusal: {error}") from None
        else:
            raise RuntimeError("an escaping symlink must be refused")


def smoke() -> None:
    _smoke_custom_code()
    import struct
    import tempfile

    def fake_safetensors(path: Path, names: list[str]) -> None:
        header = {
            name: {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}
            for name in names
        }
        blob = json.dumps(header).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\x00" * 16)

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)

        merged = root / "merged"
        merged.mkdir()
        (merged / "config.json").write_text("{}\n", encoding="utf-8")
        (merged / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")
        fake_safetensors(merged / "model.safetensors", ["layer.weight"])
        report = describe(merged)
        if report["kind"] != "merged_model" or not report["tokenizer_present"]:
            raise RuntimeError(f"merged misread: {report}")
        if report["tensor_count"] != 1:
            raise RuntimeError(f"tensor inventory wrong: {report}")
        first = report["weight_sha256"]
        fake_safetensors(merged / "model.safetensors", ["layer.weight", "layer.bias"])
        if describe(merged)["weight_sha256"] == first:
            raise RuntimeError("the weight hash must follow content")

        reference = root / "reference"
        reference.mkdir()
        (reference / "config.json").write_text("{}\n", encoding="utf-8")
        adapter = root / "adapter"
        adapter.mkdir()
        (adapter / ADAPTER_CONFIG).write_text(
            json.dumps({"peft_type": "LORA", "r": 32, "target_modules": ["q_proj"]}),
            encoding="utf-8",
        )
        fake_safetensors(adapter / "adapter_model.safetensors", ["lora_A.weight"])
        report = describe(adapter, reference)
        if report["kind"] != "peft_adapter" or report["adapter"]["r"] != 32:
            raise RuntimeError(f"adapter misread: {report}")
        try:
            describe(adapter, None)
        except ArtifactViolation:
            pass
        else:
            raise RuntimeError("an adapter with no base must be refused")
        try:
            describe(adapter, reference, require_head=True)
        except ArtifactViolation:
            pass
        else:
            raise RuntimeError("a head-requiring task must refuse a head-less delta")

        head = root / "head"
        head.mkdir()
        (head / "config.json").write_text("{}\n", encoding="utf-8")
        fake_safetensors(head / "model.safetensors", ["layer.weight", "score.weight"])
        if describe(head, require_head=True)["head_tensors"] != ["score.weight"]:
            raise RuntimeError("the scalar head was not found")

        for bad in (root / "absent", root / "empty"):
            bad.mkdir(exist_ok=True) if bad.name == "empty" else None
            try:
                describe(bad)
            except ArtifactViolation:
                continue
            raise RuntimeError(f"{bad} must be refused")

        no_config = root / "no-config"
        no_config.mkdir()
        fake_safetensors(no_config / "model.safetensors", ["layer.weight"])
        try:
            describe(no_config)
        except ArtifactViolation:
            pass
        else:
            raise RuntimeError("weights without a config must be refused")
    print("artifacts.py smoke passed")


if __name__ == "__main__":
    smoke()
