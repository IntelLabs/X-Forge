"""Stopping a process together with everything it started.

Agents and benchmark workers run in sessions of their own, so signalling a process group
misses them: the tree is walked through the parent links instead. ``python -m x_forge.procs
PID [GRACE]`` does the same for a process on this host (the MCP server runs it over ssh).
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def scrubbed(env: dict[str, str], extra_prefixes: tuple[str, ...] = ()) -> dict[str, str]:
    """``env`` without the credentials of the agent that launched it: the LLM keys and the
    GitHub tokens the copilot CLI signs in with. A repo-scoped token must not reach builds,
    launchers or model code."""
    exact = ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")
    drop = ("ANTHROPIC_", "OPENAI_", *extra_prefixes)
    return {k: v for k, v in env.items() if k not in exact and not k.startswith(drop)}


def descendants(pid: int) -> list[int]:
    """Every process below ``pid``, whatever session it moved to."""
    try:
        table = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True).stdout
    except OSError:
        return []
    children: dict[int, list[int]] = {}
    for line in table.splitlines():
        parts = line.split()
        if len(parts) == 2 and all(x.isdigit() for x in parts):
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    found, todo = [], [pid]
    while todo:
        for child in children.get(todo.pop(), []):
            found.append(child)
            todo.append(child)
    return found


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # a zombie is gone as far as we care
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def kill_tree(pid: int, grace: float = 5.0) -> None:
    """Stop ``pid``'s group and every descendant, including agents and benchmark workers that
    started their own sessions; SIGKILL for what outlives ``grace`` seconds."""
    victims = [pid, *descendants(pid)]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except OSError:
            pass
        for p in victims:
            try:
                os.kill(p, sig)
            except OSError:
                pass
        if sig == signal.SIGTERM:
            end = time.time() + grace
            while time.time() < end and any(alive(p) for p in victims):
                time.sleep(0.1)


if __name__ == "__main__":
    kill_tree(int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 5.0)
