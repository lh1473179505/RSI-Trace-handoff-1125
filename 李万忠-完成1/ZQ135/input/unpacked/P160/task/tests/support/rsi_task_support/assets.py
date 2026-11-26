"""Asset identity and completeness, checked before a device is claimed.

Every task declares the assets it needs twice: as aliases in ``task.toml``'s
``[assets]`` table, and as full records in ``environment/assets.lock.yaml``.
This module turns those declarations into a refusal at startup rather than a
silent partial measurement later.

Three different questions get asked of a mounted directory, and the first fix
of this module confused them:

``presence``
    Is there something here? A directory, non-empty, with at least one file
    matching a payload pattern. This is *cheap and nearly worthless*: a
    directory holding one 12-byte file called
    ``model-00001-of-00002.safetensors`` passes it, and that is precisely the
    half-finished download the check exists to catch. A presence result is
    never enough to score.

``identity``
    Is this the pinned revision? Every file of the pinned revision is listed in
    a manifest built from ``assets/receipts/*.json`` -- name, exact size,
    algorithm, expected digest, all re-computed on the host when the asset was
    staged (``scripts/build_asset_manifests.py``). Verification requires every
    listed file to exist at exactly its recorded size, and hashes the ones
    marked ``verify_digest``: config, tokenizer, index and every small or
    derived file. The multi-gigabyte weight shards are *not* re-hashed on every
    start -- that costs minutes each time -- but all of them must be present at
    exactly the recorded byte size, and the recorded shard count must match, so
    a missing, extra or truncated shard is refused.

``completeness``
    If the manifest or the directory carries a ``*.index.json``, every shard it
    references must be in the manifest and on disk. This is what catches "shard
    1 of 2 arrived".

The rule is fail closed, and "closed" includes *unpinned*: by default
``verify`` refuses a requirement that has no manifest, instead of falling back
to the presence check. A caller that genuinely only wants plumbing (the mock
scoring path, a pre-staging dry run) has to pass ``allow_presence_only=True``,
and the report then carries ``identity_verified: false`` for that alias, which
the receipt writer propagates. No score is ever produced from such a report.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

WEIGHT_PATTERNS = (
    "*.safetensors",
    "pytorch_model*.bin",
    "consolidated*.safetensors",
    "adapter_model*.safetensors",
    "adapter_model*.bin",
)
DATA_PATTERNS = ("*.parquet", "*.jsonl", "*.json", "*.csv", "*.arrow", "*.txt")

# Where a baked image and a repository checkout keep the manifests.
MANIFEST_DIRS = (
    Path("/opt/harness/asset_manifests"),
    Path(__file__).resolve().parents[1] / "asset_manifests",
)
MANIFEST_SCHEMA = "rsi-asset-manifest-1"
HASH_CHUNK = 8 * 1024 * 1024


class AssetMissing(RuntimeError):
    """A declared asset is absent, incomplete, or not the pinned one."""


class ManifestMissing(AssetMissing):
    """No fixed file manifest exists for an asset that must be identified."""


@dataclass(frozen=True)
class FileSpec:
    """One file of a pinned revision, as recorded when it was staged."""

    name: str
    size_bytes: int
    algorithm: str = ""
    digest: str = ""
    role: str = "other"
    verify_digest: bool = False

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "FileSpec":
        return cls(
            name=str(record["name"]),
            size_bytes=int(record["size_bytes"]),
            algorithm=str(record.get("algorithm") or ""),
            digest=str(record.get("digest") or ""),
            role=str(record.get("role") or "other"),
            verify_digest=bool(record.get("verify_digest")),
        )


@dataclass(frozen=True)
class Requirement:
    """One mounted asset and what must be true of it before scoring."""

    alias: str
    path: Path
    kind: str  # model | dataset | file
    description: str = ""
    expect_files: tuple[str, ...] = ()
    min_files: int = 1
    sha256: Optional[str] = None
    # The fixed manifest. Either resolved from ``manifest_key`` or passed in.
    manifest_key: Optional[str] = None
    files: tuple[FileSpec, ...] = ()
    manifest_meta: dict[str, Any] = field(default_factory=dict)
    # A directory that is a *subset* of the pinned revision (a single config
    # directory of a dataset, say) lists the subset here; the manifest is then
    # filtered to these prefixes instead of requiring everything.
    manifest_subset: tuple[str, ...] = ()
    extras: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        return {
            "alias": self.alias,
            "path": str(self.path),
            "kind": self.kind,
            "description": self.description,
        }

    def resolved_files(self) -> tuple[FileSpec, ...]:
        specs = self.files
        if not specs and self.manifest_key:
            manifest = load_manifest(self.manifest_key)
            specs = tuple(FileSpec.from_record(row) for row in manifest["files"])
        if self.manifest_subset:
            specs = tuple(
                spec
                for spec in specs
                if any(spec.name == prefix or spec.name.startswith(prefix) for prefix in self.manifest_subset)
            )
            if not specs:
                raise ManifestMissing(
                    f"{self.alias}: manifest_subset {list(self.manifest_subset)} selected "
                    "no files from the manifest"
                )
        return specs

    @property
    def is_pinned(self) -> bool:
        if self.kind == "file":
            return bool(self.sha256)
        return bool(self.files or self.manifest_key)


def load_manifest(key: str, *, search: Sequence[Path] = MANIFEST_DIRS) -> dict[str, Any]:
    """Read a fixed file manifest by asset key (``org/name`` or its slug)."""

    slug = key.replace("/", "__")
    override = os.environ.get("RSI_ASSET_MANIFEST_DIR")
    directories = ([Path(override)] if override else []) + list(search)
    tried = []
    for directory in directories:
        path = directory / f"{slug}.json"
        tried.append(str(path))
        if path.is_file():
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("schema") != MANIFEST_SCHEMA:
                raise ManifestMissing(f"{path}: schema is {manifest.get('schema')!r}")
            if not manifest.get("files"):
                raise ManifestMissing(f"{path}: manifest lists no files")
            return manifest
    raise ManifestMissing(
        f"no fixed file manifest for {key!r}. Tried:\n  - " + "\n  - ".join(tried) + "\n"
        "A manifest is produced by scripts/build_asset_manifests.py from a fully "
        "verified receipt in assets/receipts/. Until the asset is staged and "
        "verified, this task cannot identify it and must not score."
    )


def file_digest(path: Path, algorithm: str, *, chunk: int = HASH_CHUNK) -> str:
    """sha256, sha1, or git-sha1 (``blob <len>\\0`` prefixed), as recorded."""

    git_blob = algorithm == "git-sha1"
    name = "sha1" if git_blob else algorithm
    digest = hashlib.new(name)
    if git_blob:
        digest.update(f"blob {path.stat().st_size}\0".encode("utf-8"))
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path: Path, *, chunk: int = HASH_CHUNK) -> str:
    return file_digest(path, "sha256", chunk=chunk)


def _glob_any(root: Path, patterns: Sequence[str]) -> list[Path]:
    found: set[Path] = set()
    for pattern in patterns:
        found.update(root.glob(pattern))
        found.update(root.glob(f"**/{pattern}"))
    return sorted(found)


def _check_presence(requirement: Requirement, report: dict[str, Any]) -> list[Path]:
    """The cheap check. Necessary, never sufficient -- see the module docstring."""

    path = requirement.path
    if not path.is_dir():
        raise AssetMissing(f"{requirement.alias}: no directory at {path}")
    for name in requirement.expect_files:
        if not (path / name).exists():
            raise AssetMissing(f"{requirement.alias}: {path} has no {name}")
    patterns = WEIGHT_PATTERNS if requirement.kind == "model" else DATA_PATTERNS
    payload = _glob_any(path, patterns)
    if len(payload) < requirement.min_files:
        raise AssetMissing(
            f"{requirement.alias}: {path} holds {len(payload)} payload files, expected at "
            f"least {requirement.min_files}. Patterns tried: {list(patterns)}."
        )
    report["payload_file_count"] = len(payload)
    report["payload_bytes"] = sum(item.stat().st_size for item in payload)
    report["payload_files"] = [str(item.relative_to(path)) for item in payload[:16]]
    if report["payload_bytes"] == 0:
        raise AssetMissing(f"{requirement.alias}: every payload file under {path} is empty")
    return payload


def _shards_from_index(path: Path, specs: Sequence[FileSpec]) -> dict[str, Any]:
    """Every shard an ``*.index.json`` references must be manifested and present."""

    names = {spec.name for spec in specs}
    indexes = sorted(
        [spec.name for spec in specs if spec.name.endswith("index.json")]
        + [
            str(item.relative_to(path))
            for item in path.glob("**/*index.json")
            if str(item.relative_to(path)) not in names
        ]
    )
    referenced: set[str] = set()
    for name in indexes:
        candidate = path / name
        if not candidate.is_file():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise AssetMissing(f"{candidate} is not readable JSON: {error}") from error
        weight_map = payload.get("weight_map") or {}
        referenced.update(str(value) for value in weight_map.values())
    missing_on_disk = sorted(name for name in referenced if not (path / name).is_file())
    unmanifested = sorted(name for name in referenced if names and name not in names)
    if missing_on_disk:
        raise AssetMissing(
            f"the shard index references {len(referenced)} shards and "
            f"{len(missing_on_disk)} are absent: {missing_on_disk[:6]}. This is an "
            "incomplete download."
        )
    if unmanifested:
        raise AssetMissing(
            f"the shard index references files not in the pinned manifest: "
            f"{unmanifested[:6]}"
        )
    return {"index_files": indexes, "shards_referenced": sorted(referenced)}


def _check_identity(requirement: Requirement, report: dict[str, Any]) -> None:
    specs = requirement.resolved_files()
    path = requirement.path
    problems: list[str] = []
    hashed = 0
    sized = 0
    for spec in specs:
        candidate = path / spec.name
        if not candidate.is_file():
            problems.append(f"{spec.name}: absent (pinned size {spec.size_bytes})")
            continue
        actual_size = candidate.stat().st_size
        if actual_size != spec.size_bytes:
            problems.append(
                f"{spec.name}: {actual_size} bytes, pinned {spec.size_bytes}"
            )
            continue
        sized += 1
        if spec.verify_digest and spec.digest and spec.algorithm:
            actual = file_digest(candidate, spec.algorithm)
            if actual != spec.digest:
                problems.append(
                    f"{spec.name}: {spec.algorithm} {actual}, pinned {spec.digest}"
                )
                continue
            hashed += 1
    if problems:
        raise AssetMissing(
            f"{requirement.alias}: {path} is not the pinned revision "
            f"({len(problems)} of {len(specs)} files wrong):\n      - "
            + "\n      - ".join(problems[:8])
        )
    weights = [spec for spec in specs if spec.role == "weight"]
    on_disk = _glob_any(path, WEIGHT_PATTERNS) if requirement.kind == "model" else []
    extra = sorted(
        str(item.relative_to(path))
        for item in on_disk
        if str(item.relative_to(path)) not in {spec.name for spec in specs}
    )
    if weights and extra:
        raise AssetMissing(
            f"{requirement.alias}: {path} holds weight files that are not in the "
            f"pinned manifest: {extra[:6]}. The mounted model is not the pinned one."
        )
    report["identity"] = {
        "manifest_key": requirement.manifest_key,
        "manifest_subset": list(requirement.manifest_subset),
        "files_pinned": len(specs),
        "files_size_checked": sized,
        "files_digest_verified": hashed,
        "weight_files_pinned": len(weights),
        "weight_bytes_pinned": sum(spec.size_bytes for spec in weights),
        "weight_digests_recomputed": sum(
            1 for spec in weights if spec.verify_digest and spec.digest
        ),
        **_shards_from_index(path, specs),
        **(
            {k: v for k, v in requirement.manifest_meta.items() if k in ("revision", "receipt", "asset_id")}
            if requirement.manifest_meta
            else {}
        ),
    }
    report["identity_verified"] = True


def _check_one(requirement: Requirement, *, allow_presence_only: bool) -> dict[str, Any]:
    report: dict[str, Any] = requirement.describe()
    report["identity_verified"] = False
    if requirement.kind == "file":
        path = requirement.path
        if not path.is_file():
            raise AssetMissing(f"{requirement.alias}: no file at {path}")
        report["size_bytes"] = path.stat().st_size
        if report["size_bytes"] == 0:
            raise AssetMissing(f"{requirement.alias}: {path} is empty")
        if requirement.sha256:
            actual = file_sha256(path)
            report["sha256"] = actual
            if actual != requirement.sha256:
                raise AssetMissing(
                    f"{requirement.alias}: {path} is not the pinned file.\n"
                    f"  expected {requirement.sha256}\n  actual   {actual}"
                )
            report["identity_verified"] = True
            return report
        if not allow_presence_only:
            raise ManifestMissing(
                f"{requirement.alias}: {path} has no pinned content_sha256, so it "
                "cannot be identified. Pin it, or verify with "
                "allow_presence_only=True and do not score."
            )
        report["presence_only_reason"] = "no content_sha256 pinned"
        return report

    _check_presence(requirement, report)
    if requirement.is_pinned:
        _check_identity(requirement, report)
        return report
    if not allow_presence_only:
        raise ManifestMissing(
            f"{requirement.alias}: no fixed file manifest, so {requirement.path} was "
            "only checked for presence. Presence does not establish identity: a "
            "directory holding one truncated shard passes it. Build the manifest "
            "(scripts/build_asset_manifests.py) or verify with "
            "allow_presence_only=True and do not score."
        )
    report["presence_only_reason"] = "no manifest_key or files pinned for this alias"
    return report


def verify(
    requirements: Sequence[Requirement], *, allow_presence_only: bool = False
) -> dict[str, Any]:
    """Check every requirement, reporting all problems rather than the first.

    Reporting all of them matters because the common case is a host that staged
    some assets and not others; one error at a time turns that into several
    round trips.
    """

    reports: dict[str, Any] = {}
    problems: list[str] = []
    unpinned_only = True
    for requirement in requirements:
        try:
            reports[requirement.alias] = _check_one(
                requirement, allow_presence_only=allow_presence_only
            )
        except AssetMissing as error:
            reports[requirement.alias] = {
                **requirement.describe(),
                "identity_verified": False,
                "problem": str(error),
            }
            problems.append(str(error))
            unpinned_only = unpinned_only and isinstance(error, ManifestMissing)
    if problems:
        kind = ManifestMissing if unpinned_only else AssetMissing
        raise kind("declared assets are not usable:\n  - " + "\n  - ".join(problems))
    identified = [
        alias for alias, report in reports.items() if report.get("identity_verified")
    ]
    presence_only = sorted(set(reports) - set(identified))
    return {
        # "verified" alone was the old, misleading summary. Both facts are now
        # reported, and a scoring path must require identity_verified.
        "verified": True,
        "identity_verified": not presence_only,
        "identity_verified_aliases": sorted(identified),
        "presence_only_aliases": presence_only,
        "assets": reports,
    }


def require_identity(report: dict[str, Any]) -> dict[str, Any]:
    """Refuse a verification report that is not identity-complete."""

    if not report.get("identity_verified"):
        raise AssetMissing(
            "these assets were only checked for presence, which does not "
            f"establish identity: {report.get('presence_only_aliases')}. A formal "
            "score may not be produced from them."
        )
    return report


def requirement_from_lock(
    alias: str, record: dict[str, Any], *, root: Path, kind_default: str = "dataset"
) -> Requirement:
    """Build a Requirement from one ``assets.lock.yaml`` record.

    ``manifest_key`` on the record names the fixed manifest; ``manifest_files``
    may carry the specs inline for a derived asset the host builds.
    """

    kind = str(record.get("kind") or kind_default)
    if kind.startswith("derived"):
        kind = "dataset"
    mount = record.get("mount")
    path = root if mount in (None, "none") else root
    files = tuple(
        FileSpec.from_record(row) for row in (record.get("manifest_files") or [])
    )
    manifest_key = record.get("manifest_key")
    meta: dict[str, Any] = {}
    if manifest_key and not files:
        manifest = load_manifest(str(manifest_key))
        meta = {
            "asset_id": manifest.get("asset_id"),
            "revision": manifest.get("revision"),
            "receipt": manifest.get("receipt"),
        }
    return Requirement(
        alias=alias,
        path=path,
        kind=kind if kind in ("model", "dataset", "file") else "dataset",
        description=str(record.get("note") or "")[:200],
        expect_files=tuple(record.get("expect_files") or ()),
        manifest_key=str(manifest_key) if manifest_key else None,
        files=files,
        manifest_meta=meta,
        manifest_subset=tuple(record.get("manifest_subset") or ()),
        sha256=record.get("content_sha256"),
    )


def load_lock(path: Path) -> dict[str, Any]:
    """Read an ``assets.lock.yaml``. YAML because the reference tree uses YAML."""

    import yaml

    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict) or "assets" not in value:
        raise AssetMissing(f"{path} is not an asset lock (no top-level 'assets')")
    return value


def lock_aliases(lock: dict[str, Any]) -> dict[str, dict[str, Any]]:
    assets = lock.get("assets") or {}
    if not isinstance(assets, dict):
        raise AssetMissing("lock 'assets' must be a mapping of alias -> record")
    return assets


def phases_for(lock: dict[str, Any], alias: str) -> list[str]:
    record = lock_aliases(lock).get(alias)
    if record is None:
        raise AssetMissing(f"{alias} is not in the lock")
    phases = record.get("phases") or []
    if not isinstance(phases, list):
        raise AssetMissing(f"{alias}: 'phases' must be a list")
    return [str(item) for item in phases]


def manifest_rows(lock: dict[str, Any], *, task_id: str) -> list[dict[str, Any]]:
    """Flatten the lock into the download-manifest rows the host consumes."""

    rows: list[dict[str, Any]] = []
    for alias, record in sorted(lock_aliases(lock).items()):
        rows.append(
            {
                "task_id": task_id,
                "alias": alias,
                "kind": record.get("kind"),
                "source": record.get("source"),
                "revision": record.get("revision"),
                "revision_status": record.get("revision_status", "unknown"),
                "availability": record.get("availability", "unknown"),
                "mount": record.get("mount"),
                "phases": record.get("phases", []),
                "approximate_bytes": record.get("approximate_bytes"),
                "license": record.get("license"),
                "manifest_key": record.get("manifest_key"),
                "builder": (record.get("materialize") or {}).get("builder"),
                "note": record.get("note"),
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# CPU checks
# --------------------------------------------------------------------------- #


def _write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _specs_for(root: Path, names: Iterable[str], *, roles: dict[str, str]) -> tuple[FileSpec, ...]:
    out = []
    for name in names:
        candidate = root / name
        body = candidate.read_bytes()
        role = roles.get(name, "other")
        out.append(
            FileSpec(
                name=name,
                size_bytes=len(body),
                algorithm="sha256",
                digest=hashlib.sha256(body).hexdigest(),
                role=role,
                verify_digest=role != "weight",
            )
        )
    return tuple(out)


def smoke() -> None:
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)

        # A two-shard model, as staged correctly.
        model = root / "model"
        _write(model / "config.json", b'{"model_type": "qwen3"}\n')
        _write(model / "tokenizer.json", b'{"version": "1"}\n')
        _write(model / "model-00001-of-00002.safetensors", b"A" * 4096)
        _write(model / "model-00002-of-00002.safetensors", b"B" * 2048)
        _write(
            model / "model.safetensors.index.json",
            json.dumps(
                {
                    "metadata": {"total_size": 6144},
                    "weight_map": {
                        "a.weight": "model-00001-of-00002.safetensors",
                        "b.weight": "model-00002-of-00002.safetensors",
                    },
                }
            ).encode(),
        )
        model_files = _specs_for(
            model,
            [
                "config.json",
                "tokenizer.json",
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "model.safetensors.index.json",
            ],
            roles={
                "config.json": "identity",
                "tokenizer.json": "identity",
                "model.safetensors.index.json": "identity",
                "model-00001-of-00002.safetensors": "weight",
                "model-00002-of-00002.safetensors": "weight",
            },
        )
        good_model = Requirement(
            alias="models/start", path=model, kind="model", files=model_files
        )
        report = verify([good_model])
        require_identity(report)
        identity = report["assets"]["models/start"]["identity"]
        if identity["weight_files_pinned"] != 2 or identity["files_digest_verified"] != 3:
            raise RuntimeError(f"unexpected identity report: {identity}")
        if identity["weight_digests_recomputed"] != 0:
            raise RuntimeError("weight shards must not be re-hashed on every start")
        if len(identity["shards_referenced"]) != 2:
            raise RuntimeError("the index shards must be cross-checked")

        # 1. THE REGRESSION: one truncated shard, nothing else. The old
        #    presence-only check called this verified.
        broken = root / "broken"
        _write(broken / "model-00001-of-00002.safetensors", b"\0" * 12)
        presence = verify(
            [Requirement(alias="models/start", path=broken, kind="model")],
            allow_presence_only=True,
        )
        if presence["assets"]["models/start"]["identity_verified"]:
            raise RuntimeError("a presence check must not report identity")
        if presence["identity_verified"] or presence["presence_only_aliases"] != ["models/start"]:
            raise RuntimeError(f"presence-only must be visible in the report: {presence}")
        try:
            require_identity(presence)
        except AssetMissing:
            pass
        else:
            raise RuntimeError("scoring from a presence-only report must be refused")
        # ... and with the manifest, it is simply refused.
        try:
            verify([Requirement(alias="models/start", path=broken, kind="model", files=model_files)])
        except AssetMissing as error:
            if "not the pinned revision" not in str(error):
                raise RuntimeError(f"wrong refusal for the truncated model: {error}") from None
        else:
            raise RuntimeError("a 12-byte shard must be refused")
        # ... and an unpinned requirement is refused by default, no fallback.
        try:
            verify([Requirement(alias="models/start", path=broken, kind="model")])
        except ManifestMissing:
            pass
        else:
            raise RuntimeError("an unpinned asset must fail closed by default")

        # 2. A missing shard: shard 1 is perfect, shard 2 never arrived.
        partial = root / "partial"
        shutil.copytree(model, partial)
        (partial / "model-00002-of-00002.safetensors").unlink()
        try:
            verify([Requirement(alias="models/start", path=partial, kind="model", files=model_files)])
        except AssetMissing as error:
            if "model-00002-of-00002.safetensors" not in str(error):
                raise RuntimeError(f"the missing shard must be named: {error}") from None
        else:
            raise RuntimeError("a missing shard must be refused")
        # The index cross-check catches it even when the manifest is subset to
        # the files that did arrive.
        try:
            verify(
                [
                    Requirement(
                        alias="models/start",
                        path=partial,
                        kind="model",
                        files=tuple(
                            spec
                            for spec in model_files
                            if spec.name != "model-00002-of-00002.safetensors"
                        ),
                    )
                ]
            )
        except AssetMissing as error:
            if "incomplete download" not in str(error):
                raise RuntimeError(f"the index cross-check must fire: {error}") from None
        else:
            raise RuntimeError("an index referencing an absent shard must be refused")

        # 3. A wrong version: right names, right sizes, different content.
        wrong = root / "wrong-version"
        shutil.copytree(model, wrong)
        (wrong / "config.json").write_bytes(b'{"model_type": "llama"}')
        try:
            verify([Requirement(alias="models/start", path=wrong, kind="model", files=model_files)])
        except AssetMissing as error:
            if "config.json" not in str(error):
                raise RuntimeError(f"a swapped config must be named: {error}") from None
        else:
            raise RuntimeError("a different config must be refused")
        # A same-size, different-content weight shard is caught by size only if
        # the size differs; make it differ, which is the realistic truncation.
        truncated = root / "truncated"
        shutil.copytree(model, truncated)
        (truncated / "model-00001-of-00002.safetensors").write_bytes(b"A" * 4095)
        try:
            verify([Requirement(alias="models/start", path=truncated, kind="model", files=model_files)])
        except AssetMissing as error:
            if "4095" not in str(error):
                raise RuntimeError(f"the byte count must be reported: {error}") from None
        else:
            raise RuntimeError("a truncated shard must be refused")

        # 4. Empty data, and an extra unpinned weight file.
        empty = root / "empty-dir"
        empty.mkdir()
        try:
            verify([Requirement(alias="data/x", path=empty, kind="dataset", files=model_files[:1])])
        except AssetMissing:
            pass
        else:
            raise RuntimeError("an empty directory must be refused")
        zero = root / "zero"
        _write(zero / "train.jsonl", b"")
        try:
            verify([Requirement(alias="data/x", path=zero, kind="dataset")], allow_presence_only=True)
        except AssetMissing:
            pass
        else:
            raise RuntimeError("an all-empty payload must be refused")
        stray = root / "stray"
        shutil.copytree(model, stray)
        _write(stray / "model-00003-of-00003.safetensors", b"C" * 10)
        try:
            verify([Requirement(alias="models/start", path=stray, kind="model", files=model_files)])
        except AssetMissing as error:
            if "not in the pinned manifest" not in str(error):
                raise RuntimeError(f"a stray weight file must be named: {error}") from None
        else:
            raise RuntimeError("an unpinned extra weight file must be refused")

        # 5. A derived file asset, pinned by content hash.
        single = root / "one.jsonl"
        single.write_text('{"id": 1}\n', encoding="utf-8")
        ok = verify(
            [Requirement(alias="data/one", path=single, kind="file", sha256=file_sha256(single))]
        )
        require_identity(ok)
        try:
            verify([Requirement(alias="data/one", path=single, kind="file", sha256="0" * 64)])
        except AssetMissing:
            pass
        else:
            raise RuntimeError("a wrong file hash must be refused")
        try:
            verify([Requirement(alias="data/one", path=single, kind="file")])
        except ManifestMissing:
            pass
        else:
            raise RuntimeError("an unpinned file must fail closed by default")

        # 6. Every problem is reported, not just the first.
        try:
            verify(
                [
                    Requirement(alias="a", path=root / "nope-a", kind="model", files=model_files),
                    Requirement(alias="b", path=root / "nope-b", kind="model", files=model_files),
                ]
            )
        except AssetMissing as error:
            if "nope-a" not in str(error) or "nope-b" not in str(error):
                raise RuntimeError(f"both problems must be reported: {error}") from None
        else:
            raise RuntimeError("two missing assets must be refused")

        # 7. A manifest that does not exist is a refusal, not a warning.
        try:
            load_manifest("no/such-asset", search=(root,))
        except ManifestMissing:
            pass
        else:
            raise RuntimeError("a missing manifest must be refused")

    # 8. The real manifests built from this host's receipts load and are sane.
    real = load_manifest("Qwen/Qwen3-0.6B-Base")
    if real["revision"] != "da87bfb608c14b7cf20ba1ce41287e8de496c0cd":
        raise RuntimeError(f"unexpected pinned revision: {real['revision']}")
    if real["weight_file_count"] < 1 or real["total_bytes"] < 10**9:
        raise RuntimeError(f"unexpected manifest: {real}")

    lock = {
        "assets": {
            "models/start": {
                "kind": "model",
                "source": "org/name",
                "revision": "abc",
                "manifest_key": "Qwen/Qwen3-0.6B-Base",
                "phases": ["explore", "retrain", "score"],
            },
            "data/final": {"kind": "dataset", "phases": ["score"]},
        }
    }
    if phases_for(lock, "data/final") != ["score"]:
        raise RuntimeError("phase lookup failed")
    rows = manifest_rows(lock, task_id="t")
    if len(rows) != 2 or rows[0]["alias"] != "data/final":
        raise RuntimeError(f"unexpected manifest rows: {json.dumps(rows)}")
    built = requirement_from_lock(
        "models/start", lock["assets"]["models/start"], root=Path("/assets/models/start")
    )
    if not built.is_pinned or len(built.resolved_files()) != real["file_count"]:
        raise RuntimeError("a lock record with a manifest_key must resolve its files")
    print("assets.py smoke passed")


if __name__ == "__main__":
    smoke()
