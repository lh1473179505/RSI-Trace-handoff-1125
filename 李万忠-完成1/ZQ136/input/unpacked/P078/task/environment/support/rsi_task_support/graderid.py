"""Grader identity: one explicit, general protocol declaration per task.

Why this module exists
----------------------
The scoring code *is* the metric. So every task must say, in ``task.toml``,
which grading implementation produces its numbers and must pin that
implementation by identity, so a silently edited comparator cannot pass as the
same measurement.

Earlier this check was math-only: it imported ``rsi_task_support.mathgrade``
unconditionally and demanded the pinned JustRL ``grade_answer_verl`` id, its
file digest and a *CAS* description from every task. A reward-model task, a
pairwise-preference task or any other non-math task could then only pass by
copying math fields it does not use. That made the contract a lie for those
tasks, so identity is now declared per *kind* and verified against what the
task really runs:

* ``pinned_upstream_math_file`` -- the math tier. Unchanged and still strict:
  the grader id and the sha256 must equal the pinned
  ``rsi_task_support.mathgrade`` constants, the vendored file on disk is
  re-digested, and because the pinned grader's second branch is a sympy
  equality check the task must declare ``grader_is_cas = true`` with a
  ``grader_cas_scope`` sentence.
* ``task_local_code`` -- the grading rule lives in the task's own harness
  files (string/JSON parsing, pairwise accuracy, a reward-head readout, ...).
  The task lists those files and pins their *content* digest; this module
  recomputes it from disk and also cross-checks the ``GRADER_ID`` /
  ``GRADER_SHA256`` constants the grade module exposes. No CAS claim is
  required, and a CAS claim without a scope sentence is refused.
* ``pinned_upstream_non_math_file`` -- a vendored upstream non-math grader
  (an RM-bench scorer, a judge-output parser, ...). The task names the
  vendored path and its digest; this module re-digests that exact file and, if
  a provenance record is named, requires it to carry the same digest.

Nothing is "skipped" for non-math tasks: each kind verifies a real artefact.
An unrecognised ``grader_kind`` is a refusal, never a pass -- see
``register_kind`` for the extension path.

CPU only: no model, no network, no GPU. ``smoke()`` exercises every branch on
temporary files.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

SUPPORT_ROOT = Path(__file__).resolve().parents[1]

# Fields every kind must declare, whatever it grades.
GENERIC_REQUIRED = (
    "grade_module",
    "grader",
    "grader_kind",
    "grader_origin",
    "grader_tiers",
)
# The math-specific vocabulary. Only the math kind may be asked for these.
CAS_FIELDS = ("grader_is_cas", "grader_cas_scope")


class GraderContractError(ValueError):
    """The declaration is not a valid grader-identity declaration."""


@dataclass
class GraderCheck:
    """Outcome of one declaration check. ``failures`` empty == accepted."""

    kind: Optional[str] = None
    failures: list[str] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failures

    def fail(self, message: str) -> None:
        self.failures.append(message)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint_files(root: Path, relative_paths: list[str]) -> str:
    """Stable digest of a set of grading files.

    Defined once here so a task cannot invent its own rule: for each declared
    path, in the declared order, feed ``"<relpath>\\n<sha256>\\n"`` into one
    sha256. Renaming a grading file, reordering the list or editing any byte
    changes the fingerprint.
    """

    digest = hashlib.sha256()
    for relative in relative_paths:
        target = root / relative
        if not target.is_file():
            raise GraderContractError(f"declared grader file is absent: {relative}")
        digest.update(f"{relative}\n{sha256_file(target)}\n".encode())
    return digest.hexdigest()


def _require(check: GraderCheck, metrics: dict[str, Any], names: tuple[str, ...]) -> None:
    for name in names:
        value = metrics.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            check.fail(f"x-rsi.metrics.{name} is required for grader_kind={check.kind!r}")


def _forbid_unused_cas(check: GraderCheck, metrics: dict[str, Any]) -> None:
    """A non-math kind may stay silent about CAS, but must not claim one loosely."""

    if metrics.get("grader_is_cas") is True:
        scope = metrics.get("grader_cas_scope")
        if not isinstance(scope, str) or len(scope) < 20:
            check.fail(
                "grader_is_cas=true needs a grader_cas_scope sentence naming the "
                "branch that reaches symbolic equality; drop the flag if this "
                "grader does no symbolic comparison"
            )
    elif metrics.get("grader_cas_scope") is not None:
        check.fail("grader_cas_scope is declared but grader_is_cas is not true")


# --------------------------------------------------------------------------
# kind: pinned_upstream_math_file  (the existing, strict math tier)
# --------------------------------------------------------------------------
def _check_pinned_upstream_math_file(
    check: GraderCheck,
    metrics: dict[str, Any],
    task_path: Optional[Path],
    support_root: Path,
) -> None:
    _require(check, metrics, GENERIC_REQUIRED + ("grader_sha256",) + CAS_FIELDS)
    try:
        if str(support_root) not in sys.path:
            sys.path.insert(0, str(support_root))
        from rsi_task_support import mathgrade  # noqa: PLC0415
    except Exception as error:  # noqa: BLE001
        check.fail(f"the pinned math grader loader does not import: {error!r}")
        return

    if metrics.get("grader") != mathgrade.GRADER_ID:
        check.fail(
            f"task.toml grader={metrics.get('grader')!r} but the pinned loader "
            f"provides {mathgrade.GRADER_ID!r}"
        )
    if metrics.get("grader_sha256") != mathgrade.GRADER_SHA256:
        check.fail(
            f"task.toml grader_sha256={metrics.get('grader_sha256')!r} but the "
            f"pinned grader hashes to {mathgrade.GRADER_SHA256!r}"
        )
    # Re-digest the file on disk, not just the constant.
    try:
        identity = mathgrade.grader_identity()
        check.facts["grader_path"] = identity.get("grader_path")
        if identity.get("grader_sha256") != mathgrade.GRADER_SHA256:
            check.fail("the vendored math grader on disk is not the pinned file")
    except Exception as error:  # noqa: BLE001
        check.fail(f"the vendored math grader could not be identity-checked: {error!r}")

    # The pinned grader's second branch is a sympy equality check, so the
    # declaration must say CAS rather than claim a pure string comparator.
    if metrics.get("grader_is_cas") is not True:
        check.fail(
            "grader_is_cas must be true for this kind: the pinned grader's second "
            "branch is a sympy equality check (see rsi_task_support.mathgrade)"
        )
    scope = metrics.get("grader_cas_scope")
    if not isinstance(scope, str) or len(scope) < 20:
        check.fail(
            "grader_cas_scope must describe which branch is CAS-backed and that "
            "scores are not comparable with other comparators"
        )


# --------------------------------------------------------------------------
# kind: task_local_code  (ordinary non-math graders written for the task)
# --------------------------------------------------------------------------
def _check_task_local_code(
    check: GraderCheck,
    metrics: dict[str, Any],
    task_path: Optional[Path],
    support_root: Path,
) -> None:
    _require(check, metrics, GENERIC_REQUIRED + ("grader_sha256", "grader_files"))
    _forbid_unused_cas(check, metrics)
    files = metrics.get("grader_files")
    if not isinstance(files, list) or not files or not all(isinstance(f, str) for f in files):
        check.fail("grader_files must be a non-empty list of task-relative paths")
        return
    if task_path is None:
        check.fail("grader_files cannot be verified without a task directory")
        return
    try:
        actual = fingerprint_files(task_path, files)
    except GraderContractError as error:
        check.fail(str(error))
        return
    check.facts["grader_fingerprint"] = actual
    check.facts["grader_files"] = list(files)
    if metrics.get("grader_sha256") != actual:
        check.fail(
            f"task.toml grader_sha256={metrics.get('grader_sha256')!r} but the "
            f"declared grading files fingerprint to {actual!r} "
            "(sha256 over '<relpath>\\n<file sha256>\\n' in declared order)"
        )
    # The grading code must also identify itself, so a file swap inside the
    # harness cannot keep the task.toml id.
    constants = _module_constants(task_path / str(metrics.get("grade_module")))
    if constants is None:
        check.fail(f"grade module is not readable: {metrics.get('grade_module')!r}")
        return
    declared_id = constants.get("GRADER_ID")
    if declared_id is not None and declared_id != metrics.get("grader"):
        check.fail(
            f"task.toml grader={metrics.get('grader')!r} but the grade module's "
            f"GRADER_ID={declared_id!r}"
        )
    declared_hash = constants.get("GRADER_SHA256")
    if declared_hash is not None and declared_hash != actual:
        check.fail(
            f"the grade module pins GRADER_SHA256={declared_hash!r} but its own "
            f"grading files fingerprint to {actual!r}"
        )
    if declared_id is None:
        check.fail(
            "the grade module must expose GRADER_ID so the running code names the "
            "comparator it is"
        )


# --------------------------------------------------------------------------
# kind: pinned_upstream_non_math_file  (vendored upstream non-math scorer)
# --------------------------------------------------------------------------
def _check_pinned_upstream_non_math_file(
    check: GraderCheck,
    metrics: dict[str, Any],
    task_path: Optional[Path],
    support_root: Path,
) -> None:
    _require(check, metrics, GENERIC_REQUIRED + ("grader_sha256", "grader_vendor_path"))
    _forbid_unused_cas(check, metrics)
    relative = metrics.get("grader_vendor_path")
    if not isinstance(relative, str) or not relative:
        return
    roots = [support_root] + ([task_path] if task_path is not None else [])
    found = None
    for root in roots:
        candidate = root / relative
        if candidate.is_file():
            found = candidate
            break
    if found is None:
        check.fail(
            f"vendored grader {relative!r} was not found under "
            + " or ".join(str(r) for r in roots)
        )
        return
    actual = sha256_file(found)
    check.facts["grader_path"] = str(found)
    check.facts["grader_sha256_actual"] = actual
    if metrics.get("grader_sha256") != actual:
        check.fail(
            f"task.toml grader_sha256={metrics.get('grader_sha256')!r} but "
            f"{found} hashes to {actual!r}"
        )
    provenance = metrics.get("grader_provenance")
    if isinstance(provenance, str) and provenance:
        record = None
        for root in roots:
            candidate = root / provenance
            if candidate.is_file():
                record = candidate
                break
        if record is None:
            check.fail(f"grader_provenance {provenance!r} was not found")
        elif actual not in record.read_text(encoding="utf-8", errors="replace"):
            check.fail(f"{record} does not record the sha256 of the vendored grader")


KindChecker = Callable[[GraderCheck, dict[str, Any], Optional[Path], Path], None]

GRADER_KINDS: dict[str, dict[str, Any]] = {
    "pinned_upstream_math_file": {
        "checker": _check_pinned_upstream_math_file,
        "needs_cas_declaration": True,
        "summary": (
            "a byte-pinned upstream math final-answer grader loaded through "
            "rsi_task_support.mathgrade (currently JustRL grade_answer_verl)"
        ),
    },
    "task_local_code": {
        "checker": _check_task_local_code,
        "needs_cas_declaration": False,
        "summary": (
            "grading rules implemented in the task's own harness files, pinned by "
            "a fingerprint over those files"
        ),
    },
    "pinned_upstream_non_math_file": {
        "checker": _check_pinned_upstream_non_math_file,
        "needs_cas_declaration": False,
        "summary": "a vendored upstream non-math scorer file, pinned by sha256",
    },
}


def register_kind(
    name: str,
    checker: KindChecker,
    summary: str,
    needs_cas_declaration: bool = False,
) -> None:
    """Extension path for a genuinely new grading protocol.

    A new kind must verify something real about the code or constants that
    produce the score (a file digest, a pinned package version, a judge-model
    manifest id, ...). Registering a kind whose checker accepts anything is the
    one thing this contract exists to prevent.
    """

    if name in GRADER_KINDS:
        raise GraderContractError(f"grader kind {name!r} is already registered")
    GRADER_KINDS[name] = {
        "checker": checker,
        "needs_cas_declaration": needs_cas_declaration,
        "summary": summary,
    }


def check_grader_declaration(
    metrics: dict[str, Any],
    task_path: Optional[Path] = None,
    support_root: Path = SUPPORT_ROOT,
) -> GraderCheck:
    """Verify one task's grader-identity declaration. Never raises on content."""

    check = GraderCheck()
    kind = metrics.get("grader_kind")
    if not isinstance(kind, str) or not kind:
        check.fail(
            "x-rsi.metrics.grader_kind is required: name the grading protocol "
            "explicitly, one of " + ", ".join(sorted(GRADER_KINDS))
        )
        return check
    check.kind = kind
    entry = GRADER_KINDS.get(kind)
    if entry is None:
        check.fail(
            f"unknown grader_kind={kind!r}; registered kinds are "
            + ", ".join(sorted(GRADER_KINDS))
            + ". Add one with rsi_task_support.graderid.register_kind and a checker "
            "that verifies a real identity of the scoring code; an unknown kind is "
            "refused rather than waved through"
        )
        return check
    check.facts["grader_kind"] = kind
    check.facts["grader_kind_summary"] = entry["summary"]
    if not entry["needs_cas_declaration"]:
        check.facts["cas_declaration_required"] = False
    entry["checker"](check, metrics, task_path, support_root)
    return check


def _module_constants(path: Path) -> Optional[dict[str, Any]]:
    """Read ``NAME = <literal>`` assignments without importing (no side effects)."""

    import ast

    if not path.is_file():
        return None
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return None
    out: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    out[target.id] = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    continue
    return out


def smoke() -> None:
    """CPU self-check: every branch, on temporary files. No model, no network."""

    # 1. the real math declaration of this batch still passes, unchanged.
    if str(SUPPORT_ROOT) not in sys.path:
        sys.path.insert(0, str(SUPPORT_ROOT))
    from rsi_task_support import mathgrade  # noqa: PLC0415

    math_metrics = {
        "grade_module": "harness/grade.py",
        "grader": mathgrade.GRADER_ID,
        "grader_kind": "pinned_upstream_math_file",
        "grader_sha256": mathgrade.GRADER_SHA256,
        "grader_origin": "pinned verbatim upstream copy, see vendor PROVENANCE.json",
        "grader_tiers": "the identical file grades both tiers; absence is a refusal",
        "grader_is_cas": True,
        "grader_cas_scope": "partial: mathd normalisation first, then a sympy equality check",
    }
    result = check_grader_declaration(math_metrics)
    if not result.ok:
        raise RuntimeError(f"the pinned math declaration must pass: {result.failures}")

    # 2. a wrong digest and a wrong grader id are both refused.
    for mutation in ({"grader_sha256": "0" * 64}, {"grader": "my_own_comparator"}):
        bad = dict(math_metrics, **mutation)
        if check_grader_declaration(bad).ok:
            raise RuntimeError(f"mutated math declaration must be refused: {mutation}")
    if check_grader_declaration(dict(math_metrics, grader_is_cas=False)).ok:
        raise RuntimeError("a math declaration denying CAS must be refused")

    # 3. an ordinary non-math grader passes on its own identity, with no CAS
    #    fields, and is refused on a wrong fingerprint.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "harness").mkdir()
        body = (
            "GRADER_ID = 'pairwise_choice_parser_v1'\n"
            "def grade(a, b):\n    return float(a == b)\n"
        )
        (root / "harness" / "grade.py").write_text(body, encoding="utf-8")
        files = ["harness/grade.py"]
        fingerprint = fingerprint_files(root, files)
        local = {
            "grade_module": "harness/grade.py",
            "grader": "pairwise_choice_parser_v1",
            "grader_kind": "task_local_code",
            "grader_sha256": fingerprint,
            "grader_files": files,
            "grader_origin": "written for this task; no upstream comparator is claimed",
            "grader_tiers": "the identical file grades both tiers; absence is a refusal",
        }
        result = check_grader_declaration(local, task_path=root)
        if not result.ok:
            raise RuntimeError(f"a plain non-math grader must pass: {result.failures}")
        if result.facts.get("cas_declaration_required") is not False:
            raise RuntimeError("non-math kinds must not require a CAS declaration")
        if check_grader_declaration(dict(local, grader_sha256="1" * 64), task_path=root).ok:
            raise RuntimeError("a wrong fingerprint must be refused")
        if check_grader_declaration(dict(local, grader="other_id"), task_path=root).ok:
            raise RuntimeError("an id that the grading code does not claim must be refused")
        if check_grader_declaration(dict(local, grader_is_cas=True), task_path=root).ok:
            raise RuntimeError("a bare CAS claim must be refused")
        # editing the grading code invalidates the pin
        (root / "harness" / "grade.py").write_text(body + "# edited\n", encoding="utf-8")
        if check_grader_declaration(local, task_path=root).ok:
            raise RuntimeError("an edited grading file must invalidate the pin")

        # 4. a vendored non-math scorer, pinned by sha256 plus provenance.
        (root / "vendor").mkdir()
        scorer = root / "vendor" / "rm_scorer.py"
        scorer.write_text("def score(x):\n    return 0.0\n", encoding="utf-8")
        digest = sha256_file(scorer)
        (root / "vendor" / "PROVENANCE.json").write_text(
            json.dumps({"sha256": digest, "origin": "example upstream scorer"}),
            encoding="utf-8",
        )
        vendored = {
            "grade_module": "harness/grade.py",
            "grader": "example_upstream_rm_scorer",
            "grader_kind": "pinned_upstream_non_math_file",
            "grader_sha256": digest,
            "grader_vendor_path": "vendor/rm_scorer.py",
            "grader_provenance": "vendor/PROVENANCE.json",
            "grader_origin": "vendored upstream scorer, digest recorded in PROVENANCE.json",
            "grader_tiers": "the identical file grades both tiers; absence is a refusal",
        }
        if not check_grader_declaration(vendored, task_path=root).ok:
            raise RuntimeError("a vendored non-math scorer must pass on its own digest")
        if check_grader_declaration(dict(vendored, grader_sha256="2" * 64), task_path=root).ok:
            raise RuntimeError("a wrong vendored digest must be refused")

    # 5. unknown and missing kinds are refusals, not passes.
    if check_grader_declaration(dict(math_metrics, grader_kind="model_judge_tbd")).ok:
        raise RuntimeError("an unknown grader_kind must be refused")
    stripped = {k: v for k, v in math_metrics.items() if k != "grader_kind"}
    if check_grader_declaration(stripped).ok:
        raise RuntimeError("a missing grader_kind must be refused")


if __name__ == "__main__":
    smoke()
    print("graderid: ok")
