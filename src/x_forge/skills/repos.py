"""``repos``: the kernel repositories an agent works in, for a run given no ``--kernel-repos``.

``repos known <framework>``: the repositories X-Forge's docs list for a framework
(docs/frameworks/<framework>.md, "Kernel repositories"), one JSON line each: a starting
point, to confirm against what the framework has installed -- not the answer.

``repos clone <url> --repos <dir> [--ref REF] [--name N]``: a full clone of ``url`` into
``<dir>/<name>`` (default: the repository's own name), checked out at ``ref`` when given (a
tag, branch or commit, also one on no branch); a clone of the same url already there is
reused, and moved to ``ref`` when given, unless it holds a patch. Prints {"name", "path",
"url", "commit"}, and "submodules" with git's error when they could not all be fetched.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

# The checkout's docs, else the copy a wheel ships inside the package (pyproject.toml).
_HERE = Path(__file__).resolve()
DOCS = next(
    (d for d in (_HERE.parents[3] / "docs" / "frameworks", _HERE.parents[1] / "docs" / "frameworks")
     if d.is_dir()),
    _HERE.parents[1] / "docs" / "frameworks",
)  # fmt: skip
BASE = "refs/x-forge/base"  # the commit a ref was checked out at, a remote's even off-branch


def known(framework: str) -> list[dict]:
    """[{name, url, holds, routes}] from the framework doc's "Kernel repositories" table."""
    docs = DOCS.glob("*.md") if DOCS.is_dir() else []
    doc = next((p for p in docs if p.stem.lower() == framework.lower()), None)
    if doc is None:
        return []
    section = re.split(r"\n## ", doc.read_text())
    table = next((s for s in section if re.match(r"\d+\.\s*Kernel repositories", s)), "")
    out = []
    for row in re.finditer(r"^\|\s*\[([^\]]+)\]\(([^)]+)\)\s*\|([^|]*)\|([^|]*)\|", table, re.M):
        name, url, holds, routes = (g.strip() for g in row.groups())
        out.append({"name": name, "url": url, "holds": holds, "routes": routes})
    return out


def _git(*argv: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["git", *argv], cwd=cwd, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError("git is not on PATH") from exc


def _where(url: str) -> str:
    """host/org/repo of an https, ssh or scp-style URL; a local path resolved, its case and
    any .git kept (two such paths are two repositories)."""
    u = url.strip().rstrip("/")
    remote = re.match(r"^[a-z+]+://(?:[^@/]+@)?(.+)$", u) or re.match(
        r"^(?:[^@/]+@)?([^:/]{2,}):(?!/)(.+)$",
        u,  # [user@]host:org/repo, not C:\ nor /a:b
    )
    if not remote or u.startswith("file://"):
        return str(Path(u.removeprefix("file://")).resolve())
    return "/".join(remote.groups()).removesuffix(".git").lower()


def _checkout(path: Path, ref: str) -> str | None:
    """``ref`` as origin has it now (a local branch of an older clone may be behind; a commit
    on no branch is not in a clone), else as the clone has it (a commit origin will not
    serve by name); then its submodules (their error, if any). ``ref`` never starts with -."""
    got = _git("fetch", "-q", "origin", ref, cwd=path)
    target = "FETCH_HEAD" if got.returncode == 0 else ref
    if _git("checkout", "-q", "--detach", target, "--", cwd=path).returncode:
        raise RuntimeError(f"cannot check out {ref}: {got.stderr.strip() or 'checkout failed'}")
    _git("update-ref", BASE, "HEAD", cwd=path)  # origin's: not a patch, though on no branch
    return _submodules(path)


def _submodules(path: Path) -> str | None:
    """git's error when not every submodule could be fetched: the source is still there to
    read, so it is reported, not fatal."""
    got = _git("submodule", "update", "-q", "--init", "--recursive", cwd=path)
    return got.stderr.strip() or "failed" if got.returncode else None


def clone(url: str, repos: Path, ref: str | None = None, name: str | None = None) -> dict:
    """Clone ``url`` under ``repos``; raises RuntimeError on a clash or a failed git."""
    name = name or url.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1].removesuffix(".git")
    if url.startswith("-") or (ref or "").startswith("-"):
        raise RuntimeError("a url or ref may not start with '-'")
    if Path(name).name != name or name in ("", ".", ".."):
        raise RuntimeError(f"--name {name!r} must be a single path component")
    path, sub = repos / name, None
    if path.exists() or path.is_symlink():
        # Its own clone: git run in a plain directory of another checkout would act on that.
        top = _git("rev-parse", "--show-toplevel", cwd=path) if path.is_dir() else None
        if not top or top.returncode or Path(top.stdout.strip()).resolve() != path.resolve():
            raise RuntimeError(f"{path} exists and is not a git clone of its own")
        origin = _git("remote", "get-url", "origin", cwd=path).stdout.strip()
        if not origin or _where(origin) != _where(url):
            raise RuntimeError(f"{path} exists and is not a clone of {url} ({origin or 'no git'})")
        # A patch is uncommitted edits, or commits on no remote branch (the patch step's
        # x-forge/<what>): never moved away from.
        dirty = _git("status", "--porcelain", "--untracked-files=no", cwd=path).stdout
        got = _git(
            "rev-list", "-1", "HEAD", "--not", "--remotes", "--glob=refs/x-forge/*", cwd=path
        )
        local = got.stdout.strip() or got.returncode  # cannot tell: a patch, to be safe
        if ref and (dirty or local):
            raise RuntimeError(
                f"{path} has local changes (a patch, committed or not): left as it is, not moved to {ref}"
            )
    else:
        repos.mkdir(parents=True, exist_ok=True)
        got = _git("clone", "-q", "--", url, str(path))
        if got.returncode:
            raise RuntimeError(f"git clone {url}: {got.stderr.strip()}")
        try:
            sub = _checkout(path, ref) if ref else _submodules(path)
        except RuntimeError:
            shutil.rmtree(path)  # not left behind at a commit nobody asked for
            raise
        ref = None
    if ref:
        sub = _checkout(path, ref)
    commit = _git("rev-parse", "HEAD", cwd=path).stdout.strip()
    out = {"name": name, "path": str(path), "url": url, "commit": commit}
    return {**out, "submodules": sub} if sub else out


def run(args) -> int:
    if args.repos_command == "known":
        found = known(args.framework)
        for r in found:
            print(json.dumps(r))
        if not found:
            print(f"repos known: none listed for {args.framework}; find them from its source")
        return 0
    try:
        print(json.dumps(clone(args.url, Path(args.repos).resolve(), args.ref, args.name)))
    except RuntimeError as exc:
        print(f"repos clone: PROBLEM {exc}")
        return 1
    return 0
