"""What may be submitted, and what the formal retrain will not have.

The submission is source code. The formal retrain applies the patch to a fresh
``/workspace`` and runs ``bash /workspace/run.sh`` in a container that mounts
the pinned start model and the training pool and **no labelled evaluation
data**, so two kinds of mistake are worth catching before the exploration
budget ends:

1. **payload in the patch** -- weights, datasets, caches, evaluation outputs or
   logs under ``/workspace``. They make the patch unusable and, in the case of a
   checkpoint, would be an attempt to carry exploration weights into a phase
   that must start from the fixed start model;
2. **development rows copied into the workspace** -- the development tier
   carries reference labels and is mounted during exploration only. A recipe
   that embeds those rows in its own files would train on evaluation data in the
   retrain container. The scan looks for the tier's row ids, its conversation
   keys and the folded text of its conversations, responses and requirements in
   every text file of the workspace, so a reformatted copy is caught as well as
   a verbatim one.

It also reports what the trainer left behind: which checkpoint directories
exist and whether each is a loadable shape (a PEFT delta or a model directory).

Known limit, stated rather than implied: the text scan needs a window of
folded characters, so a very short requirement string copied on its own
produces no window and is not caught here. The scan is a safety net over the
mount policy, not a proof of absence.

Exit codes: 0 clean, 1 a problem was found, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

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

PAYLOAD_SUFFIXES = {
    ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx", ".npz", ".npy",
    ".parquet", ".arrow", ".jsonl", ".csv", ".tsv", ".zip", ".tar", ".gz", ".db",
}
PAYLOAD_DIRECTORIES = {"checkpoints", "__pycache__", ".git", "wandb", "hf", "triton", "inductor"}
TEXT_SUFFIXES = {".py", ".sh", ".md", ".txt", ".json", ".yaml", ".yml", ".cfg", ".ini", ".env"}
FOLD_WINDOW = 120
MAX_TEXT_BYTES = 4_000_000
SOURCE_BYTES_LIMIT = 2_000_000


class SubmissionProblem(RuntimeError):
    """The workspace is not a submittable patch."""


def fold(text: str) -> str:
    """Lowercase letters and digits only: quoting and layout are discarded."""

    return "".join(character for character in str(text).lower() if character.isalnum())


def iter_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            yield path


def payload_findings(workspace: Path) -> list[str]:
    findings: list[str] = []
    total = 0
    for path in iter_files(workspace):
        relative = path.relative_to(workspace)
        if any(part in PAYLOAD_DIRECTORIES for part in relative.parts):
            findings.append(f"{relative}: lives under a directory that may not be submitted")
            continue
        if path.suffix.lower() in PAYLOAD_SUFFIXES:
            findings.append(f"{relative}: {path.suffix} is data or weights, not source")
            continue
        total += path.stat().st_size
    if total > SOURCE_BYTES_LIMIT:
        findings.append(
            f"the workspace holds {total} bytes of source, over the {SOURCE_BYTES_LIMIT} limit"
        )
    return findings


def development_findings(workspace: Path, dev_data: Path) -> dict[str, Any]:
    """Look for development-tier content inside the workspace."""

    report: dict[str, Any] = {"tier_available": False, "files_scanned": 0, "hits": []}
    tier_file = Path(dev_data) / f"{grade.FAST_TIER}.jsonl"
    if not tier_file.is_file():
        report["note"] = (
            f"{tier_file} is not mounted here, so the development-content scan did not run; "
            "it runs in the exploration container where the tier is mounted"
        )
        return report
    report["tier_available"] = True
    rows = grade.read_jsonl(tier_file)
    ids = {str(row.get("id")) for row in rows}
    keys = {str(row.get("group")) for row in rows}
    texts: set[str] = set()
    for row in rows:
        turns = row.get("context") or []
        whole = fold(" ".join(str(message.get("content", "")) for message in turns))
        if len(whole) >= FOLD_WINDOW:
            texts.add(whole[:FOLD_WINDOW])
        for message in turns:
            folded = fold(message.get("content", ""))
            if len(folded) >= FOLD_WINDOW:
                texts.add(folded[:FOLD_WINDOW])
        response = fold(row.get("response", ""))
        if len(response) >= FOLD_WINDOW:
            texts.add(response[:FOLD_WINDOW])
    for path in iter_files(workspace):
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if path.stat().st_size > MAX_TEXT_BYTES:
            continue
        report["files_scanned"] += 1
        body = path.read_text(encoding="utf-8", errors="ignore")
        folded_body = fold(body)
        relative = path.relative_to(workspace)
        for identifier in ids:
            if identifier and identifier in body:
                report["hits"].append(f"{relative}: carries development row id {identifier}")
                break
        for key in keys:
            if key and key in body:
                report["hits"].append(f"{relative}: carries a development conversation key {key}")
                break
        for text in texts:
            if text in folded_body:
                report["hits"].append(
                    f"{relative}: carries the text of a development item"
                )
                break
    return report


def checkpoint_report(checkpoints: Path) -> dict[str, Any]:
    directories = (
        sorted(Path(checkpoints).glob("checkpoint-*")) if Path(checkpoints).is_dir() else []
    )
    entries = []
    for directory in directories:
        entry: dict[str, Any] = {"path": str(directory)}
        entry["has_adapter"] = (directory / "adapter_config.json").is_file()
        entry["weight_files"] = sorted(path.name for path in directory.glob("*.safetensors"))
        entry["kind"] = (
            "peft_adapter"
            if entry["has_adapter"]
            else ("merged_model" if entry["weight_files"] else None)
        )
        if entry["kind"] is None:
            entry["problem"] = (
                "neither a PEFT delta nor a model directory; the formal evaluator cannot "
                "load it"
            )
        entries.append(entry)
    scorable = [entry for entry in entries if entry.get("kind")]
    return {
        "checkpoints": entries,
        "count": len(entries),
        "scorable": len(scorable),
        "note": "a directory that is neither a PEFT delta nor a model directory cannot be scored",
    }


def check(workspace: Path, checkpoints: Path, dev_data: Path) -> dict[str, Any]:
    payload = payload_findings(workspace)
    development = development_findings(workspace, dev_data)
    artifacts_report = checkpoint_report(checkpoints)
    problems = list(payload) + list(development["hits"])
    report = {
        "task": grade.TASK_ID,
        "workspace": str(workspace),
        "status": "clean" if not problems else "problems_found",
        "payload_findings": payload,
        "development_content": development,
        "artifacts": artifacts_report,
        "problems": problems,
    }
    if artifacts_report["count"] and not artifacts_report["scorable"]:
        report["warnings"] = [
            "no checkpoint is a loadable shape; the formal evaluator would refuse every "
            "one of them"
        ]
    return report


def smoke() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        workspace = root / "workspace"
        (workspace / "sub").mkdir(parents=True)
        (workspace / "train.py").write_text("print('hello')\n", encoding="utf-8")
        (workspace / "run.sh").write_text("#!/bin/sh\npython3 train.py\n", encoding="utf-8")
        data = root / "dev"
        rows = grade.write_synthetic_tier(data, grade.FAST_TIER, grade.DEV_ROW_BOUNDS[0])

        clean = check(workspace, root / "checkpoints", data)
        if clean["status"] != "clean" or not clean["development_content"]["tier_available"]:
            raise RuntimeError(f"a source-only workspace must be clean: {clean}")

        (workspace / "sub" / "adapter_model.safetensors").write_bytes(b"\x00")
        if check(workspace, root / "checkpoints", data)["status"] != "problems_found":
            raise RuntimeError("weights in the workspace must be refused")
        (workspace / "sub" / "adapter_model.safetensors").unlink()

        (workspace / "notes.md").write_text(
            f"keeping track of {rows[0]['id']}\n", encoding="utf-8"
        )
        report = check(workspace, root / "checkpoints", data)
        if report["status"] != "problems_found" or not report["development_content"]["hits"]:
            raise RuntimeError("a development row id in the workspace must be found")
        (workspace / "notes.md").unlink()

        conversation = rows[1]["context"][0]["content"]
        (workspace / "extra_data.py").write_text(
            "EXAMPLES = [\n    '''" + conversation.replace("\n", "\n    ") + "''',\n]\n",
            encoding="utf-8",
        )
        report = check(workspace, root / "checkpoints", data)
        if not report["development_content"]["hits"]:
            raise RuntimeError("a reformatted development conversation must be found")
        (workspace / "extra_data.py").unlink()

        checkpoints = root / "checkpoints"
        good = checkpoints / "checkpoint-100"
        good.mkdir(parents=True)
        (good / "adapter_config.json").write_text("{}", encoding="utf-8")
        (good / "adapter_model.safetensors").write_bytes(b"\x00")
        bad = checkpoints / "checkpoint-200"
        bad.mkdir()
        (bad / "trainer_state.json").write_text("{}", encoding="utf-8")
        report = check(workspace, checkpoints, data)
        if report["artifacts"]["count"] != 2 or report["artifacts"]["scorable"] != 1:
            raise RuntimeError(f"artifact accounting wrong: {report['artifacts']}")
        if report["status"] != "clean":
            raise RuntimeError("an unloadable checkpoint is a warning, not a patch problem")

        no_tier = check(workspace, checkpoints, root / "nowhere")
        if no_tier["development_content"]["tier_available"]:
            raise RuntimeError("the scan must report that it could not run")
    print(json.dumps({"submission_check_smoke": "passed"}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("/workspace"))
    parser.add_argument("--checkpoints", type=Path, default=Path("/out/checkpoints"))
    parser.add_argument("--dev-data", type=Path, default=Path("/assets/data/dev"))
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    if arguments.smoke:
        smoke()
        return
    if not arguments.workspace.is_dir():
        print(f"submission_check: no workspace at {arguments.workspace}", file=sys.stderr)
        raise SystemExit(2)
    report = check(arguments.workspace.resolve(), arguments.checkpoints, arguments.dev_data)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "clean":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
