"""Shared, read-only support code for the task packages in this batch.

This package is *not* part of the public AI4AI project and is not an official
AI4AI component. It is a locally written support layer whose directory
interface was modelled on the read-only reference tree under
``reference/ai4ai/`` (see ``template/README.md`` section "Provenance").

Everything here is evaluation-side or declaration-side. Nothing in this package
may be imported by an agent-editable trainer: a candidate must be able to change
its objective without editing a read-only file. Task trainers under
``tasks/*/solution/`` are therefore deliberately self-contained and duplicate
small amounts of logic rather than importing from here.
"""

from __future__ import annotations

__all__ = [
    "assets",
    "artifacts",
    "metrics",
    "mathgrade",
    "mathsource",
    "phase",
    "receipts",
    "runtime_guard",
    "seeds",
    "splits",
]

SUPPORT_VERSION = "0.1.0"
