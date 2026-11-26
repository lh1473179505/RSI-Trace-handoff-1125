"""The declared assets of this task, as identity requirements.

One place builds the requirement lists both evaluators use, so the development
probe and the formal score check the *same* kind of thing: a real file identity,
never mere presence.

* the two scored tiers and the manifest beside each are pinned by sha256 in
  ``derived_pins.json``, written by a real build of the staged snapshot. The
  expected digests are never recomputed from the candidate's copy;
* the pinned start model is pinned by a fixed per-file specification in
  ``start_model_filespecs.json``: every file of the pinned revision with its
  exact size, and a digest for the small identity files. That file was
  projected from the host receipt that verified the revision file by file; it
  is task-local so that this package does not have to write into the shared
  manifest directory.

Nothing here falls back to ``allow_presence_only``: an asset without a fixed
identity is a refusal.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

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

from rsi_task_support import assets  # noqa: E402

PINS_FILE = "derived_pins.json"
START_FILESPECS_FILE = "start_model_filespecs.json"
START_ASSET_ID = "the pinned start model declared in task.toml"


class AssetDeclarationError(RuntimeError):
    """This package's own identity files are missing or unusable."""


def pins() -> dict[str, Any]:
    path = HERE / PINS_FILE
    if not path.is_file():
        raise AssetDeclarationError(f"{path} is absent; the derived tiers have no pinned identity")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "pinned_from_a_real_build":
        raise AssetDeclarationError(
            f"{path} carries status {payload.get('status')!r}: no score may be produced from "
            "tiers whose digests do not come from a real build"
        )
    return payload


def start_model_filespecs() -> tuple[assets.FileSpec, ...]:
    path = HERE / START_FILESPECS_FILE
    if not path.is_file():
        raise AssetDeclarationError(
            f"{path} is absent; the start model cannot be identified and this task must not score"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != assets.MANIFEST_SCHEMA:
        raise AssetDeclarationError(f"{path}: schema is {payload.get('schema')!r}")
    rows = payload.get("files") or []
    if not rows:
        raise AssetDeclarationError(f"{path} lists no files")
    return tuple(assets.FileSpec.from_record(row) for row in rows)


def tier_requirements(data: Path, tier: str) -> list[assets.Requirement]:
    """File identity of one scored tier and of the manifest beside it."""

    pinned = pins()
    file_digest = pinned.get(f"{tier}_file_sha256")
    manifest_digest = pinned.get(f"{tier}_manifest_sha256")
    if not file_digest or not manifest_digest:
        raise AssetDeclarationError(
            f"{PINS_FILE} carries no digest pair for the {tier!r} tier; an unpinned tier may "
            "not be measured"
        )
    return [
        assets.Requirement(
            alias=f"data/{tier}",
            path=Path(data) / f"{tier}.jsonl",
            kind="file",
            description=f"the {tier} item tier of this task",
            sha256=file_digest,
        ),
        assets.Requirement(
            alias=f"data/{tier}.manifest",
            path=Path(data) / f"{tier}.manifest.json",
            kind="file",
            description=f"the build manifest the {tier} tier is identified by",
            sha256=manifest_digest,
        ),
    ]


def start_model_requirement(path: Path) -> assets.Requirement:
    return assets.Requirement(
        alias="models/start",
        path=Path(path),
        kind="model",
        description="the pinned start model a PEFT delta is applied to",
        expect_files=("config.json",),
        files=start_model_filespecs(),
        manifest_meta={"source": START_FILESPECS_FILE},
    )


def smoke() -> None:
    payload = pins()
    for tier in ("dev", "final", "train"):
        for key in (f"{tier}_file_sha256", f"{tier}_manifest_sha256", f"{tier}_membership_digest"):
            if not payload.get(key):
                raise RuntimeError(f"{PINS_FILE} is missing {key}")
    specs = start_model_filespecs()
    if not any(spec.name == "config.json" and spec.verify_digest for spec in specs):
        raise RuntimeError("the start model specification must hash config.json")
    if not any(spec.role == "weight" for spec in specs):
        raise RuntimeError("the start model specification must list at least one weight file")
    requirement = start_model_requirement(Path("/assets/models/start"))
    if not requirement.is_pinned:
        raise RuntimeError("the start model requirement must be pinned")
    print(json.dumps({"task_assets_smoke": "passed", "start_files": len(specs)}))


if __name__ == "__main__":
    smoke()
