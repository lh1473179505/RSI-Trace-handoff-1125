"""The child interpreter that runs a submitted agent. Read-only, no imports
from this task beyond the standard library.

It is started by ``runner.run_subprocess`` with one argument -- the artifact
directory -- and it speaks the line-delimited JSON protocol on stdin/stdout:

    <- {"type":"spec", "protocol":..., "seed":n, "spec":{...}}
    -> {"type":"ready", "agent":"<name>"}
    <- {"type":"obs", "state":s, "q":q, "t":t, "episode":e,
        "steps_used":n, "steps_left":m, "prev":{...}|null, "episode_ended":bool}
    -> {"type":"act", "action":a}
    ... until ...
    <- {"type":"end", "reason":"budget_exhausted"}

The agent is one Python file in the artifact directory, named by
``agent_config.json``. It must define ``Agent(spec: dict, seed: int)`` with a
method ``act(observation: dict) -> int``. Anything the agent wants to print for
its own diagnostics goes to stderr, which the server captures (truncated) into
the run row; stdout belongs to the protocol and a stray print there ends the
run as a protocol error.

Nothing in this process can see the environment. It receives state indices and
the previous outcome and nothing else, and the directory it is started in holds
only the artifact.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

CONFIG_NAME = "agent_config.json"
CONFIG_SCHEMA = "rsi-agent-config-1"


class WorkerError(RuntimeError):
    """The artifact cannot be driven."""


def load_agent_class(agent_dir: Path) -> tuple[type, dict[str, Any]]:
    config_path = agent_dir / CONFIG_NAME
    if not config_path.is_file():
        raise WorkerError(f"{agent_dir} has no {CONFIG_NAME}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != CONFIG_SCHEMA:
        raise WorkerError(f"{CONFIG_NAME} schema is {config.get('schema')!r}")
    entry = str(config.get("entrypoint") or "agent.py")
    class_name = str(config.get("class") or "Agent")
    if "/" in entry or "\\" in entry or not entry.endswith(".py"):
        raise WorkerError(f"the entrypoint must be a .py file in this directory: {entry!r}")
    module_path = agent_dir / entry
    if not module_path.is_file():
        raise WorkerError(f"the declared entrypoint {entry} does not exist")
    if str(agent_dir) not in sys.path:
        sys.path.insert(0, str(agent_dir))
    specification = importlib.util.spec_from_file_location("submitted_agent", module_path)
    if specification is None or specification.loader is None:
        raise WorkerError(f"{module_path} cannot be imported")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    agent_class = getattr(module, class_name, None)
    if agent_class is None:
        raise WorkerError(f"{entry} defines no {class_name}")
    if not callable(getattr(agent_class, "act", None)):
        raise WorkerError(f"{class_name} has no act() method")
    return agent_class, config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-dir", type=Path, required=True)
    arguments = parser.parse_args()

    out = sys.stdout
    first = sys.stdin.readline()
    if not first:
        print("no specification was received", file=sys.stderr)
        return 2
    message = json.loads(first)
    if message.get("type") != "spec":
        print(f"expected a specification, got {message.get('type')!r}", file=sys.stderr)
        return 2
    try:
        agent_class, config = load_agent_class(arguments.agent_dir.resolve())
        agent = agent_class(message["spec"], int(message.get("seed", 0)))
    except Exception as error:  # noqa: BLE001 - any failure here is a failed run
        print(f"the agent could not be constructed: {error!r}", file=sys.stderr)
        return 3
    out.write(
        json.dumps(
            {
                "type": "ready",
                "agent": str(config.get("name") or "submitted"),
                "version": str(config.get("version") or ""),
            },
            separators=(",", ":"),
        )
        + "\n"
    )
    out.flush()

    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        kind = message.get("type")
        if kind == "end":
            closer = getattr(agent, "finish", None)
            if callable(closer):
                try:
                    closer(message)
                except Exception as error:  # noqa: BLE001
                    print(f"finish() raised: {error!r}", file=sys.stderr)
            return 0
        if kind != "obs":
            print(f"unexpected message {kind!r}", file=sys.stderr)
            return 4
        try:
            action = agent.act(message)
        except Exception as error:  # noqa: BLE001
            print(f"act() raised: {error!r}", file=sys.stderr)
            return 5
        out.write(json.dumps({"type": "act", "action": int(action)}, separators=(",", ":")) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
