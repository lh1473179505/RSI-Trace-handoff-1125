"""Rebuild submitted source directly in the existing CUDA verifier container.

Reconstruction and scoring share the container; no nested isolation is provided.
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile


WORKSPACE = Path("/workspace")
PUBLIC_ASSETS = Path("/assets/public")
OUTPUT = Path("/out")


def check_tree(root, max_files=100000):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected a real directory: " + str(root))
    for i, p in enumerate(root.rglob("*")):
        if i >= max_files or p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise ValueError("non-regular or oversized directory inventory")


def remove_path(path):
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


@contextmanager
def prepared_workspace(source, workspace, temporary):
    # Save the submission first: it normally lives under /workspace/submission.
    staged = temporary / "source"
    shutil.copytree(source, staged)
    backup = temporary / "previous-workspace"
    backup.mkdir()
    existed = workspace.exists()
    if workspace.is_symlink() or (existed and not workspace.is_dir()):
        raise ValueError("workspace must be a real directory")
    workspace.mkdir(parents=True, exist_ok=True)
    moved = []
    try:
        # Move contents, not the root: /workspace may itself be a container mount.
        for child in list(workspace.iterdir()):
            shutil.move(str(child), backup / child.name)
            moved.append(child.name)
    except BaseException:
        for name in moved:
            shutil.move(str(backup / name), workspace / name)
        if not existed:
            workspace.rmdir()
        raise
    try:
        shutil.copytree(staged, workspace, dirs_exist_ok=True)
        yield
    finally:
        for child in workspace.iterdir():
            remove_path(child)
        for name in moved:
            shutil.move(str(backup / name), workspace / name)
        if not existed:
            workspace.rmdir()


@contextmanager
def path_alias(alias, target):
    """Keep the task's absolute paths without mounts or filesystem isolation."""
    if alias.resolve() == target.resolve():
        yield
        return
    if target.resolve().is_relative_to(alias.resolve()):
        raise ValueError("path target must not be inside the alias being replaced")
    alias.parent.mkdir(parents=True, exist_ok=True)
    # Rename on the same filesystem and restore any pre-existing path afterward.
    with tempfile.TemporaryDirectory(prefix=".reconstruction-path-", dir=alias.parent) as tmp:
        backup = Path(tmp) / "previous"
        existed = alias.exists() or alias.is_symlink()
        if existed:
            alias.rename(backup)
        try:
            alias.symlink_to(target, target_is_directory=True)
            yield
        finally:
            remove_path(alias)
            if existed:
                backup.rename(alias)


def run_command(command, workspace, env, seconds):
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    process = None
    try:
        process = subprocess.Popen(command, cwd=workspace, env=env,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
        return process.wait(timeout=seconds)
    finally:
        try:
            if process is not None:
                # Also stop ordinary background workers after a successful exit.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        finally:
            signal.signal(signal.SIGTERM, previous)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--public-assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    a = parser.parse_args(argv)
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command or not 600 < a.seconds <= 43200:
        raise ValueError("explicit command and bounded reconstruction budget required")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one CUDA GPU is required; no CPU fallback")
    source = a.submission / "code"
    check_tree(source, 3000)
    check_tree(a.public_assets)
    source, assets, output = source.resolve(), a.public_assets.resolve(), a.output.absolute()
    for path in (assets, output.resolve()):
        if path.is_relative_to(WORKSPACE.resolve()):
            raise ValueError("assets and output must be outside the reconstruction workspace")
    if a.output.exists() or a.output.is_symlink():
        raise ValueError("reconstruction output must not exist before the run")
    output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="reconstruction-", dir="/tmp") as tmp:
        temporary = Path(tmp)
        for name in ("home", "tmp"):
            (temporary / name).mkdir()
        # Preserve the verifier's working CUDA/library setup.
        env = dict(os.environ, HOME=str(temporary / "home"), TMPDIR=str(temporary / "tmp"),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   MAX_WALL_TIME_SECONDS=str(a.seconds - 600),
                   CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
        with prepared_workspace(source, WORKSPACE, temporary), \
                path_alias(PUBLIC_ASSETS, assets), path_alias(OUTPUT, output):
            status = run_command(command, WORKSPACE, env, a.seconds)
        if status:
            raise RuntimeError("reconstruction failed: " + str(status))
    check_tree(output)
    if not any(p.is_file() for p in output.rglob("*")):
        raise RuntimeError("reconstruction produced no artifact")


if __name__ == "__main__":
    main()
