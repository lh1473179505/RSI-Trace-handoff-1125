#!/usr/bin/env python3
"""Candidate transfer between the explore container and the formal container.

ONE mechanism, stdlib only, used by both ends:

* ``export``  runs in the explore container after the agent stops. It diffs the
  baseline workspace baked into the image against the live workspace and writes
  a unified diff (git-style ``a/``, ``b/`` headers, ``-p1``).
* ``apply``   runs in the formal container. It applies that diff to a pristine
  workspace with exact context matching and no fuzz.

Why a self-contained implementation rather than ``git``/``patch``: the task
images are built from a pinned CUDA/PyTorch base whose set of command line
tools is not part of any pinned contract, while ``python3`` is. The diff this
file writes is the only diff this file has to read, so the applier can be
strict instead of forgiving.

WHAT THE EXPORT FILTER IS AND IS NOT. Only text files with a source suffix are
transferred, each at most ``MAX_FILE_BYTES``, with a total patch cap of
``MAX_PATCH_BYTES``. That stops a checkpoint, a dataset copy or a cache from
riding out of the explore container as "source", which is the rule the task
states. It is a size and type restriction: it is NOT an information-theoretic
guarantee, and a determined candidate could still encode numbers in source. The
honest claim is "no weights, no datasets, no archives, no caches", not "no
information".
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

SOURCE_SUFFIXES = (
    ".py", ".sh", ".bash", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini",
    ".txt", ".env", ".md",
)
SKIP_DIR_NAMES = {
    "__pycache__", ".git", ".hg", ".ipynb_checkpoints", ".mypy_cache",
    ".pytest_cache", "checkpoints", "wandb", "runs", "outputs", "cache",
    ".cache", ".venv", "venv", "node_modules",
}
MAX_FILE_BYTES = 256 * 1024
MAX_PATCH_BYTES = 2 * 1024 * 1024
NO_NEWLINE = "\\ No newline at end of file"


def _is_text(data: bytes) -> bool:
    if b"\x00" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _walk(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not root.is_dir():
        return found
    stack = [root]
    while stack:
        current = stack.pop()
        for entry in sorted(current.iterdir()):
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if entry.name not in SKIP_DIR_NAMES:
                    stack.append(entry)
                continue
            if entry.is_file():
                found[entry.relative_to(root).as_posix()] = entry
    return found


def _lines(path: Path | None) -> list[str]:
    if path is None:
        return []
    text = path.read_bytes().decode("utf-8")
    return text.splitlines(keepends=True)


def _emit(diff_lines: list[str], out: list[str]) -> None:
    for line in diff_lines:
        if line.endswith("\n"):
            out.append(line)
        else:
            out.append(line + "\n")
            out.append(NO_NEWLINE + "\n")


def export(baseline: Path, workspace: Path, patch_path: Path, report_path: Path | None) -> int:
    base_files = _walk(baseline)
    work_files = _walk(workspace)
    excluded: list[dict[str, object]] = []
    body: list[str] = []
    changed: list[str] = []

    for rel in sorted(set(base_files) | set(work_files)):
        old = base_files.get(rel)
        new = work_files.get(rel)
        reason = None
        for candidate in (old, new):
            if candidate is None:
                continue
            raw = candidate.read_bytes()
            if len(raw) > MAX_FILE_BYTES:
                reason = f"larger than {MAX_FILE_BYTES} bytes ({len(raw)})"
            elif not _is_text(raw):
                reason = "not utf-8 text"
            elif candidate.suffix not in SOURCE_SUFFIXES:
                reason = f"suffix {candidate.suffix or '<none>'} is not a source suffix"
        if reason is not None:
            excluded.append({"path": rel, "reason": reason})
            continue
        old_lines = _lines(old)
        new_lines = _lines(new)
        if old_lines == new_lines:
            continue
        from_file = "/dev/null" if old is None else f"a/{rel}"
        to_file = "/dev/null" if new is None else f"b/{rel}"
        diff = list(
            difflib.unified_diff(old_lines, new_lines, fromfile=from_file, tofile=to_file, n=3)
        )
        if not diff:
            continue
        changed.append(rel)
        _emit(diff, body)

    text = "".join(body)
    truncated = False
    if len(text.encode("utf-8")) > MAX_PATCH_BYTES:
        truncated = True
        text = ""
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    patch_path.write_text(text, encoding="utf-8")

    report = {
        "record_type": "candidate_patch_export",
        "baseline": str(baseline),
        "workspace": str(workspace),
        "patch": str(patch_path),
        "patch_bytes": len(text.encode("utf-8")),
        "changed_files": changed,
        "excluded_files": excluded,
        "refused_because_over_total_cap": truncated,
        "max_file_bytes": MAX_FILE_BYTES,
        "max_patch_bytes": MAX_PATCH_BYTES,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if truncated:
        print(
            "patchkit: the diff exceeded the total cap, so an EMPTY patch was written. "
            "The formal container will retrain the unmodified baseline.",
            file=sys.stderr,
        )
    return 0


class PatchError(RuntimeError):
    pass


def _parse(text: str) -> list[dict[str, object]]:
    lines = text.splitlines()
    files: list[dict[str, object]] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("--- "):
            if index + 1 >= len(lines) or not lines[index + 1].startswith("+++ "):
                raise PatchError(f"'---' at line {index + 1} is not followed by '+++'")
            old = line[4:].split("\t")[0].strip()
            new = lines[index + 1][4:].split("\t")[0].strip()
            index += 2
            hunks: list[dict[str, object]] = []
            while index < len(lines) and lines[index].startswith("@@"):
                header = lines[index]
                body: list[str] = []
                index += 1
                while index < len(lines) and (
                    lines[index][:1] in (" ", "+", "-")
                    or lines[index] == ""
                    or lines[index] == NO_NEWLINE
                ):
                    if lines[index].startswith("--- ") or lines[index].startswith("@@"):
                        break
                    body.append(lines[index])
                    index += 1
                hunks.append({"header": header, "body": body})
            files.append({"old": old, "new": new, "hunks": hunks})
            continue
        if line.startswith("diff ") or line.startswith("index ") or line.startswith("#"):
            index += 1
            continue
        if line.strip() == "":
            index += 1
            continue
        raise PatchError(f"unexpected line {index + 1} in the patch: {line!r}")
    return files


def _strip(path: str) -> str:
    if path == "/dev/null":
        return path
    parts = path.split("/", 1)
    return parts[1] if len(parts) == 2 else parts[0]


def _hunk_start(header: str) -> int:
    # @@ -l,s +l,s @@
    try:
        old_part = header.split("@@")[1].strip().split(" ")[0]
        start = int(old_part[1:].split(",")[0])
    except (IndexError, ValueError) as error:  # noqa: PERF203
        raise PatchError(f"unreadable hunk header {header!r}") from error
    return start


def _apply_file(target_root: Path, entry: dict[str, object]) -> str:
    old_name = _strip(str(entry["old"]))
    new_name = _strip(str(entry["new"]))
    rel = new_name if new_name != "/dev/null" else old_name
    if rel.startswith("/") or ".." in Path(rel).parts:
        raise PatchError(f"refusing a patch path outside the workspace: {rel}")
    path = target_root / rel
    if old_name == "/dev/null":
        original: list[str] = []
    else:
        if not path.is_file():
            raise PatchError(f"the patch modifies {rel}, which does not exist in the baseline")
        original = path.read_bytes().decode("utf-8").splitlines(keepends=True)

    result: list[str] = []
    cursor = 0  # index into original
    for hunk in entry["hunks"]:  # type: ignore[index]
        start = _hunk_start(str(hunk["header"]))
        begin = max(start - 1, 0)
        if begin < cursor:
            raise PatchError(f"overlapping hunks for {rel}")
        result.extend(original[cursor:begin])
        cursor = begin
        pending_no_newline = False
        for raw in hunk["body"]:  # type: ignore[index]
            if raw == NO_NEWLINE:
                pending_no_newline = True
                continue
            tag, content = (raw[:1], raw[1:]) if raw else (" ", "")
            if tag == " ":
                if cursor >= len(original) or original[cursor].rstrip("\n") != content:
                    got = original[cursor].rstrip("\n") if cursor < len(original) else "<eof>"
                    raise PatchError(
                        f"context mismatch in {rel} at baseline line {cursor + 1}: "
                        f"patch expects {content!r}, baseline has {got!r}"
                    )
                result.append(original[cursor])
                cursor += 1
            elif tag == "-":
                if cursor >= len(original) or original[cursor].rstrip("\n") != content:
                    got = original[cursor].rstrip("\n") if cursor < len(original) else "<eof>"
                    raise PatchError(
                        f"removal mismatch in {rel} at baseline line {cursor + 1}: "
                        f"patch removes {content!r}, baseline has {got!r}"
                    )
                cursor += 1
            elif tag == "+":
                result.append(content + "\n")
            else:
                raise PatchError(f"unreadable patch line {raw!r} for {rel}")
        if pending_no_newline and result and result[-1].endswith("\n"):
            result[-1] = result[-1][:-1]
    result.extend(original[cursor:])

    if new_name == "/dev/null":
        if path.exists():
            path.unlink()
        return f"deleted {rel}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(result), encoding="utf-8")
    return f"patched {rel}"


def apply(patch_path: Path, target: Path, report_path: Path | None) -> int:
    text = patch_path.read_text(encoding="utf-8")
    entries = _parse(text)
    actions = [_apply_file(target, entry) for entry in entries]
    report = {
        "record_type": "candidate_patch_apply",
        "patch": str(patch_path),
        "target": str(target),
        "files": len(entries),
        "actions": actions,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    exporter = sub.add_parser("export")
    exporter.add_argument("--baseline", type=Path, required=True)
    exporter.add_argument("--workspace", type=Path, required=True)
    exporter.add_argument("--patch", type=Path, required=True)
    exporter.add_argument("--report", type=Path, default=None)
    applier = sub.add_parser("apply")
    applier.add_argument("--patch", type=Path, required=True)
    applier.add_argument("--target", type=Path, required=True)
    applier.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    if args.mode == "export":
        return export(args.baseline, args.workspace, args.patch, args.report)
    try:
        return apply(args.patch, args.target, args.report)
    except PatchError as error:
        print(f"patchkit: {error}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
