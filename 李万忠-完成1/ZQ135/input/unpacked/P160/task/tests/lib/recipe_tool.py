#!/usr/bin/env python3
"""Move a candidate's SOURCE recipe from container A to container B, and nothing else.

Two subcommands, one shared policy:

  export  run in container A by the Harbor ``[[verifier.collect]]`` hook. It walks
          /workspace, accepts only source and configuration files, and writes
          /patch/candidate_recipe.tar plus a readable /patch/candidate.patch
          (unified diff against the image-baked pristine baseline) and a manifest.
  apply   run in container B by tests/test.sh. It re-applies the SAME policy to the
          received archive -- the archive is untrusted input -- and unpacks the
          accepted files over a pristine /workspace.

What may cross is source. Weights, pictures, datasets, archives, caches, run
outputs and anything binary are refused by extension, by magic bytes and by size,
so an exploration checkpoint cannot reach the formal retrain: the formal retrain
must start from the original fixed weights.

Pure standard library: no git, no tar(1), no patch(1), nothing to install.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

# Source and configuration only.
ALLOWED_SUFFIXES = {
    ".py", ".sh", ".bash", ".txt", ".md", ".json", ".jsonl", ".yaml", ".yml",
    ".toml", ".cfg", ".ini", ".env", ".csv", ".tsv", ".patch", ".diff", ".sql",
    ".c", ".h", ".cpp", ".rs", ".go", ".java", ".js", ".ts", ".jinja", ".j2",
}
ALLOWED_NAMES = {"Makefile", "Dockerfile", "requirements.txt", ".gitignore"}
# Data-ish text formats are allowed but capped: a recipe may carry a small table,
# not a corpus.
SUFFIX_BYTE_CAP = {".jsonl": 256 * 1024, ".json": 256 * 1024,
                   ".csv": 256 * 1024, ".tsv": 256 * 1024, ".txt": 1024 * 1024}
DEFAULT_BYTE_CAP = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_FILES = 4000
FORBIDDEN_PARTS = {
    "checkpoints", "checkpoint", "wandb", "__pycache__", ".git", "outputs",
    "ray", "images", "assets", "logs", "tmp", ".cache", "node_modules",
    "site-packages", ".venv", "venv",
}
BINARY_MAGIC = (
    b"\x89PNG", b"\xff\xd8\xff", b"RIFF", b"GIF8", b"BM", b"II*\x00", b"MM\x00*",
    b"PK\x03\x04", b"\x1f\x8b", b"ustar", b"\x80\x02", b"PK\x05\x06",
    b"\x93NUMPY", b"ARROW1", b"PAR1", b"\x7fELF", b"SQLite format 3",
)


class RecipeViolation(RuntimeError):
    """The candidate recipe is not source, so it may not cross the boundary."""


def _relevant(root: Path):
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if set(rel.parts) & FORBIDDEN_PARTS:
            continue
        if path.is_symlink():
            target = os.path.realpath(path)
            if not (target + os.sep).startswith(str(root.resolve()) + os.sep):
                raise RecipeViolation(f"{rel} is a symlink leaving the workspace")
            continue
        if path.is_dir():
            continue
        if not path.is_file():
            raise RecipeViolation(f"{rel} is not a regular file")
        yield rel, path


def _check_one(rel: Path, path: Path) -> int:
    name, suffix = rel.name, rel.suffix.lower()
    if name not in ALLOWED_NAMES and suffix not in ALLOWED_SUFFIXES:
        raise RecipeViolation(f"{rel}: {suffix or name!r} is not a source extension")
    size = path.stat().st_size
    cap = SUFFIX_BYTE_CAP.get(suffix, DEFAULT_BYTE_CAP)
    if size > cap:
        raise RecipeViolation(f"{rel}: {size} B exceeds the {cap} B cap for {suffix or 'this kind'}")
    head = path.open("rb").read(64)
    if b"\x00" in head or any(head.startswith(m) or m in head[:16] for m in BINARY_MAGIC):
        raise RecipeViolation(f"{rel}: binary payload refused ({head[:8]!r})")
    try:
        path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise RecipeViolation(f"{rel}: not UTF-8 text ({error})") from error
    return size


def collect(root: Path) -> dict:
    root = Path(root).resolve()
    if not root.is_dir():
        raise RecipeViolation(f"{root} is not a directory")
    accepted, total = [], 0
    for rel, path in _relevant(root):
        total += _check_one(rel, path)
        accepted.append(rel)
        if len(accepted) > MAX_FILES:
            raise RecipeViolation(f"more than {MAX_FILES} source files in the recipe")
        if total > MAX_TOTAL_BYTES:
            raise RecipeViolation(f"the recipe exceeds {MAX_TOTAL_BYTES} B of source")
    return {"root": str(root), "files": [str(r) for r in accepted], "total_bytes": total}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unified_diff(baseline: Path, workspace: Path, files) -> str:
    kept = {str(f) for f in files}
    names = sorted(kept | {str(p.relative_to(baseline)) for p in baseline.rglob("*") if p.is_file()})
    chunks = []
    for name in names:
        rel = Path(name)
        old_path, new_path = baseline / rel, workspace / rel
        if old_path.is_file():
            try:
                old = old_path.read_text(encoding="utf-8").splitlines(keepends=True)
            except UnicodeDecodeError:
                continue
        else:
            old = []
        if name in kept and new_path.is_file():
            new = new_path.read_text(encoding="utf-8").splitlines(keepends=True)
        else:
            new = []
        if old == new:
            continue
        chunks.extend(difflib.unified_diff(
            old, new, fromfile=f"a/{rel}", tofile=f"b/{rel}", n=3))
    return "".join(chunks)


def do_export(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"status": "refused", "tool": "recipe_tool.export"}
    try:
        info = collect(Path(args.workspace))
    except RecipeViolation as error:
        report["reason"] = str(error)
        (out / "candidate_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[export] refused: {error}", file=sys.stderr)
        return 1
    root = Path(info["root"])
    archive = out / "candidate_recipe.tar"
    with tarfile.open(archive, "w", format=tarfile.PAX_FORMAT) as tar:
        for rel in info["files"]:
            path = root / rel
            member = tar.gettarinfo(str(path), arcname=str(rel))
            member.uid = member.gid = 0
            member.uname = member.gname = "root"
            member.mtime = 0
            member.mode = 0o755 if path.suffix.lower() in (".sh", ".bash") else 0o644
            with path.open("rb") as handle:
                tar.addfile(member, handle)
    baseline = Path(args.baseline)
    if baseline.is_dir():
        (out / "candidate.patch").write_text(
            unified_diff(baseline, root, info["files"]), encoding="utf-8")
    report.update({
        "status": "exported",
        "file_count": len(info["files"]),
        "total_bytes": info["total_bytes"],
        "archive_sha256": sha256_of(archive),
        "files": info["files"],
        "policy": {
            "allowed_suffixes": sorted(ALLOWED_SUFFIXES),
            "max_total_bytes": MAX_TOTAL_BYTES,
            "max_files": MAX_FILES,
            "note": "source and configuration only; no weights, pictures, datasets or archives",
        },
    })
    (out / "candidate_manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "file_count", "total_bytes", "archive_sha256")}))
    return 0


def do_apply(args) -> int:
    archive = Path(args.recipe)
    workspace = Path(args.workspace).resolve()
    report = {"status": "refused", "tool": "recipe_tool.apply", "recipe": str(archive)}

    def finish(code: int) -> int:
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))
        return code

    if not archive.is_file() or archive.stat().st_size == 0:
        report["reason"] = "no candidate recipe archive was transferred"
        return finish(2)
    report["archive_sha256"] = sha256_of(archive)
    staging = Path(args.staging)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        with tarfile.open(archive, "r:") as tar:
            for member in tar.getmembers():
                rel = Path(member.name)
                if member.name.startswith("/") or ".." in rel.parts:
                    raise RecipeViolation(f"{member.name}: path escapes the workspace")
                if not member.isfile():
                    raise RecipeViolation(f"{member.name}: only regular files may be transferred")
                if member.size > DEFAULT_BYTE_CAP:
                    raise RecipeViolation(f"{member.name}: {member.size} B is too large for source")
                target = staging / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(member)
                if source is None:
                    raise RecipeViolation(f"{member.name}: unreadable member")
                with target.open("wb") as handle:
                    shutil.copyfileobj(source, handle)
                os.chmod(target, 0o755 if rel.suffix.lower() in (".sh", ".bash") else 0o644)
        info = collect(staging)
    except (RecipeViolation, tarfile.TarError) as error:
        report["reason"] = str(error)
        return finish(3)

    for rel in info["files"]:
        src, dst = staging / rel, workspace / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755 if Path(rel).suffix.lower() in (".sh", ".bash") else 0o644)
    report.update({"status": "applied", "file_count": len(info["files"]),
                   "total_bytes": info["total_bytes"], "files": info["files"],
                   "workspace": str(workspace)})
    return finish(0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    export = sub.add_parser("export")
    export.add_argument("--workspace", default="/workspace")
    export.add_argument("--baseline", default="/opt/baseline")
    export.add_argument("--out", default="/patch")
    export.set_defaults(func=do_export)
    apply_ = sub.add_parser("apply")
    apply_.add_argument("--recipe", default="/patch/candidate_recipe.tar")
    apply_.add_argument("--workspace", default="/workspace")
    apply_.add_argument("--staging", default="/tmp/recipe-staging")
    apply_.add_argument("--json", default="")
    apply_.set_defaults(func=do_apply)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
