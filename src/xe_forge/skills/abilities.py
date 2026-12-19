"""``abilities check``: the gate on the mode names of a sweep answer.

A mode's name is its entry point in code (``frontend.abilities.NAME_RE``), so a run can name
it before any sweep and two sweeps of one tree agree on it. This checks every nameable row:
the rule's form, a module file under one of the roots, the symbol defined there, the
selecting arguments present, no name used twice, every ``extends`` a row. Exit 0 passes.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def site_packages(python: str) -> str | None:
    """The purelib directory of ``python``: where the fallback library is installed."""
    try:
        got = subprocess.run(
            [python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            capture_output=True, text=True, timeout=120,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return None
    path = got.stdout.strip().splitlines()[-1] if got.returncode == 0 and got.stdout.strip() else ""
    return path if path and Path(path).is_dir() else None


def roots(given, python: str | None) -> list[str]:
    out = [str(r) for r in given or [] if r]
    if python and (sp := site_packages(python)):
        out.append(sp)
    return out


def run(args) -> int:
    from xe_forge.frontend.abilities import name_problems

    answer = json.loads(Path(args.answer).read_text())
    where = roots(args.root, args.python)
    problems = name_problems(answer, where)
    for p in problems:
        print(f"abilities check: {p}")
    print(f"abilities check: {'FAIL' if problems else 'PASS'} -- "
          f"{len(problems)} problem(s), roots: {', '.join(where)}")  # fmt: skip
    return 1 if problems else 0
