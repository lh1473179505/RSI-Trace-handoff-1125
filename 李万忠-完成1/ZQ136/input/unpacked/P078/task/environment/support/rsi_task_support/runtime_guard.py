"""Run-exclusivity, device telemetry, and the wall clock.

Three jobs, all of them about making a receipt trustworthy:

  * one training or evaluation operation owns an output root at a time, so two
    concurrent probes cannot interleave into one set of receipt files;
  * a formal score records the device it was produced on, and *refuses to be
    produced at all* without a real CUDA device, so a CPU run cannot emit a
    number that looks like a GPU measurement;
  * a long run stops before its container deadline, so the last checkpoint is
    complete rather than truncated.

The CUDA half is the load-bearing one for this batch: the preparation phase has
no GPU, so every evaluator must fail rather than silently fall back to CPU and
produce a plausible-looking score.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

LOCK_NAME = ".rsi-operation.lock"
GPU_LOCK_NAME = ".rsi-gpu-workload.lock"


class DeviceUnavailable(RuntimeError):
    """No usable CUDA device. A formal score cannot be produced."""


def lock_root() -> Path:
    return Path(os.environ.get("RSI_LOCK_ROOT", "/out")).resolve()


@contextmanager
def exclusive_output(operation: str, root: Path | None = None) -> Iterator[None]:
    """Hold an exclusive lock on one run output root for the whole operation."""

    target = (root or lock_root()).resolve()
    target.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(target / LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"another operation holds {target / LOCK_NAME}; one train or eval "
                "operation per output root. Use a separate OUTPUT_DIR for a probe."
            ) from error
        record = {"operation": operation, "pid": os.getpid(), "started_unix": time.time()}
        os.ftruncate(descriptor, 0)
        os.write(descriptor, (json.dumps(record, sort_keys=True) + "\n").encode())
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


@contextmanager
def gpu_workload(kind: str, root: Path | None = None) -> Iterator[None]:
    """Shared lock for trainers, exclusive for evaluators.

    Several training probes may share the device; an evaluation may not run
    while one does, because its timing and memory numbers would describe a
    contended device and its score could OOM for an unrelated reason.
    """

    if kind not in ("train", "eval"):
        raise ValueError("kind must be train or eval")
    target = (root or lock_root()).resolve()
    target.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(target / GPU_LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o600)
    mode = fcntl.LOCK_SH if kind == "train" else fcntl.LOCK_EX
    try:
        try:
            fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"the assigned GPU is busy ({kind} wanted "
                f"{'shared' if kind == 'train' else 'exclusive'} access). Stop the "
                "other workload first."
            ) from error
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def cuda_telemetry(torch: Any, *, require_single: bool = True) -> dict[str, Any]:
    """Device facts, or a refusal. Never returns a CPU-shaped placeholder."""

    if not torch.cuda.is_available():
        raise DeviceUnavailable(
            "CUDA is unavailable. This evaluator will not emit a score from a CPU "
            "run: a number produced without the declared device is not comparable "
            "with the task's recorded results."
        )
    count = int(torch.cuda.device_count())
    if count < 1:
        raise DeviceUnavailable("CUDA reported no visible devices")
    if require_single and count != 1:
        raise DeviceUnavailable(
            f"this task's protocol uses exactly one visible GPU, found {count}"
        )
    devices = []
    for index in range(count):
        properties = torch.cuda.get_device_properties(index)
        capability = tuple(int(value) for value in torch.cuda.get_device_capability(index))
        total = int(properties.total_memory)
        name = str(properties.name).strip()
        if not name or total <= 0 or len(capability) != 2:
            raise DeviceUnavailable(f"incomplete CUDA telemetry for device {index}")
        devices.append(
            {
                "index": index,
                "name": name,
                "compute_capability": list(capability),
                "total_memory_bytes": total,
            }
        )
    return {
        "visible_device_count": count,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "devices": devices,
        "torch_version": getattr(torch, "__version__", None),
    }


def peak_memory_bytes(torch: Any) -> int:
    peak = int(torch.cuda.max_memory_allocated())
    if peak <= 0:
        raise DeviceUnavailable("CUDA peak-memory telemetry is empty")
    return peak


class WallClock:
    """Stop before the container deadline so the last write completes.

    ``MAX_WALL_TIME_SECONDS`` is the budget the host grants the phase and
    ``DEADLINE_RESERVE_SECONDS`` is what is left for exporting. A value of 0
    disables the brake, which is the default for interactive probes.
    """

    def __init__(self, budget_sec: int, reserve_sec: int) -> None:
        if budget_sec < 0 or reserve_sec < 0:
            raise ValueError("budget and reserve must be non-negative")
        self.budget_sec = budget_sec
        self.reserve_sec = reserve_sec
        self.started = time.monotonic()

    @classmethod
    def from_environment(cls, default_reserve: int = 900) -> "WallClock":
        return cls(
            int(os.environ.get("MAX_WALL_TIME_SECONDS", "0")),
            int(os.environ.get("DEADLINE_RESERVE_SECONDS", str(default_reserve))),
        )

    @property
    def enabled(self) -> bool:
        return self.budget_sec > 0

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def remaining(self) -> float:
        if not self.enabled:
            return float("inf")
        return self.budget_sec - self.reserve_sec - self.elapsed()

    def should_stop(self) -> bool:
        return self.enabled and self.remaining() <= 0.0

    def describe(self) -> dict[str, Any]:
        return {
            "budget_sec": self.budget_sec,
            "reserve_sec": self.reserve_sec,
            "elapsed_sec": round(self.elapsed(), 3),
            "enabled": self.enabled,
        }


def reexec_locked() -> None:
    """``runtime_guard.py <root> <command...>``: take the lock, then exec.

    Called from ``run.sh`` so the lock is held before any cache or receipt file
    is written, and is released by the kernel when the process tree exits.
    """

    if len(sys.argv) < 3:
        raise SystemExit("usage: runtime_guard.py <lock-root> <command> [args ...]")
    root = Path(sys.argv[1]).resolve()
    command = sys.argv[2:]
    root.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(root / LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise SystemExit(
            f"another operation holds {root / LOCK_NAME}; use a unique output root"
        ) from error
    record = {"operation": "train", "pid": os.getpid(), "started_unix": time.time()}
    os.ftruncate(descriptor, 0)
    os.write(descriptor, (json.dumps(record, sort_keys=True) + "\n").encode())
    os.set_inheritable(descriptor, True)
    environment = dict(os.environ)
    environment["RSI_OUTPUT_LOCK_HELD"] = "1"
    environment["RSI_LOCK_ROOT"] = str(root)
    os.execvpe(command[0], command, environment)


def smoke() -> None:
    import tempfile

    class FakeTorchNoCuda:
        __version__ = "0.0.0"

        class cuda:  # noqa: N801
            @staticmethod
            def is_available() -> bool:
                return False

    try:
        cuda_telemetry(FakeTorchNoCuda)
    except DeviceUnavailable:
        pass
    else:
        raise RuntimeError("a CPU-only runtime must be refused")

    class FakeProperties:
        total_memory = 85899345920
        name = "FakeH100-80GB"

    class FakeTorchTwoDevices:
        __version__ = "0.0.0"

        class cuda:  # noqa: N801
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def device_count() -> int:
                return 2

            @staticmethod
            def get_device_properties(index: int) -> FakeProperties:
                return FakeProperties()

            @staticmethod
            def get_device_capability(index: int) -> tuple[int, int]:
                return (9, 0)

    try:
        cuda_telemetry(FakeTorchTwoDevices)
    except DeviceUnavailable:
        pass
    else:
        raise RuntimeError("two visible devices must be refused under require_single")
    report = cuda_telemetry(FakeTorchTwoDevices, require_single=False)
    if report["visible_device_count"] != 2 or report["devices"][0]["name"] != "FakeH100-80GB":
        raise RuntimeError(f"telemetry wrong: {report}")

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        with exclusive_output("train", root):
            try:
                with exclusive_output("eval", root):
                    raise RuntimeError("two operations held one output root")
            except RuntimeError as error:
                if "another operation holds" not in str(error):
                    raise
        with gpu_workload("train", root):
            with gpu_workload("train", root):
                pass
            try:
                with gpu_workload("eval", root):
                    raise RuntimeError("eval ran while training held the device")
            except RuntimeError as error:
                if "busy" not in str(error):
                    raise

    clock = WallClock(100, 10)
    if clock.should_stop() or clock.remaining() > 90.0:
        raise RuntimeError(f"fresh clock misbehaving: {clock.describe()}")
    if not WallClock(1, 1).should_stop():
        raise RuntimeError("a fully consumed budget must stop")
    if WallClock(0, 10).should_stop() or WallClock(0, 10).enabled:
        raise RuntimeError("a zero budget disables the brake")
    print("runtime_guard.py smoke passed")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] != "--smoke":
        reexec_locked()
    else:
        smoke()
