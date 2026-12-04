"""X-Forge as a Model Context Protocol server (``x-forge-mcp``).

Lets VS Code's GitHub Copilot, and any other MCP client, call X-Forge's tools. The
server runs the same ``x-forge-skill`` and ``x-forge`` programs a person would, as child
processes, so the acceptance gates (correctness, benchmarking, trial finalize) are the
ones the CLI applies and nothing here re-implements them.

Short tools (analyze, validate, benchmark, query) run to completion and return a
structured result. Optimization takes minutes to hours, so ``optimize_kernel`` and
``optimize_model`` start a job and return its id; ``job_status`` reports it and
``cancel_job`` stops it (the whole process group, so builds and benchmarks die too).

GPU work can run on another machine: set ``X_FORGE_MCP_REMOTE`` to a command prefix such
as ``ssh gpu-box``. Every child process is then started as ``<prefix> '<command>'``;
paths must name the same files there (a shared filesystem).
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from x_forge.models import DSL
from x_forge.procs import kill_tree as _kill_tree

SKILL = [sys.executable, "-m", "x_forge.skills"]
CLI = [sys.executable, "-m", "x_forge.cli"]
TAIL_CHARS = 4000
NARGS_FLAGS = {"only"}  # one flag followed by every value; any other list repeats the flag


def _short_timeout() -> float:
    return float(os.environ.get("X_FORGE_MCP_TIMEOUT", "1800"))


def _remote_prefix() -> list[str]:
    return shlex.split(os.environ.get("X_FORGE_MCP_REMOTE", ""))


def _wrap(cmd: list[str], cwd: str | None, pidfile: Path | None = None) -> list[str]:
    """``cmd`` as the host runs it: locally, or through the remote prefix. A ``pidfile``
    (on the shared filesystem) receives the remote process's pid, for ``_stop``."""
    prefix = _remote_prefix()
    if not prefix:
        return cmd
    line = shlex.join(["x-forge-skill" if cmd[:3] == SKILL else "x-forge", *cmd[3:]])
    if pidfile is not None:
        line = f"{{ echo $$ > {shlex.quote(str(pidfile))}; exec {line}; }}"
    return [*prefix, f"cd {shlex.quote(cwd or os.getcwd())} && {line}"]  # shared checkout


def _args(**flags: Any) -> list[str]:
    """``--flag value`` pairs for each flag that is set; a True flag stands alone. A list
    repeats its flag (``action="append"`` options), except the ``nargs`` flags."""
    out: list[str] = []
    for key, value in flags.items():
        if value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(value, (list, tuple)):
            if key in NARGS_FLAGS:
                out.extend([flag, *map(str, value)])
            else:
                for v in value:
                    out.extend([flag, str(v)])
            continue
        out.append(flag)
        if value is not True:
            out.append(str(value))
    return out


def _read_suffix(path: Path, size: int = 1 << 20) -> str:
    """The last ``size`` bytes of a file, so polling a long log stays cheap."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - size))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def _tail(text: str) -> str:
    return text if len(text) <= TAIL_CHARS else "...\n" + text[-TAIL_CHARS:]


def _json_in(text: str) -> Any:
    """The JSON a tool printed, if it printed one object or array."""
    for start in (text.find("{"), text.find("[")):
        if start < 0:
            continue
        try:
            return json.JSONDecoder().raw_decode(text[start:])[0]
        except json.JSONDecodeError:
            continue
    return None


def _stop(proc: subprocess.Popen, pidfile: Path | None, grace: float = 5.0) -> None:
    """Stop a child and everything under it. Over ``X_FORGE_MCP_REMOTE`` the local process is
    only the ssh client, so the remote tree, found through the pid its shell recorded, goes
    first; the connection closing is not enough to stop it."""
    prefix = _remote_prefix()
    if prefix and pidfile is not None:
        try:
            remote_pid = int(pidfile.read_text().strip())
            subprocess.run([*prefix, f"python3 -m x_forge.procs {remote_pid} {grace}"],
                           capture_output=True, timeout=grace + 60)  # fmt: skip
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    _kill_tree(proc.pid, grace)


def run_short(cmd: list[str], cwd: str | None = None, timeout: float | None = None) -> dict:
    """Run a tool to completion: ``{ok, exit_code, output, data}``; never raises."""
    timeout = timeout or _short_timeout()
    pidfile = JOBS.log_dir / f"pid-{uuid.uuid4().hex[:8]}" if _remote_prefix() else None
    if pidfile:
        pidfile.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.Popen(
            _wrap(cmd, cwd, pidfile), cwd=None if _remote_prefix() else cwd, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, env=os.environ.copy(), start_new_session=True,
        )  # fmt: skip
    except OSError as exc:
        return {"ok": False, "exit_code": None, "output": str(exc), "data": None}
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        if pidfile:
            pidfile.unlink(missing_ok=True)
    except subprocess.TimeoutExpired:
        _stop(proc, pidfile)  # the benchmark's measurement worker lives in its own session
        proc.communicate()
        if pidfile:
            pidfile.unlink(missing_ok=True)
        return {"ok": False, "exit_code": None, "output": f"timed out after {timeout:.0f}s",
                "data": None}  # fmt: skip
    text = stdout + (("\n" + stderr) if stderr.strip() else "")
    return {"ok": proc.returncode == 0, "exit_code": proc.returncode, "output": _tail(text),
            "data": _json_in(stdout)}  # fmt: skip


# ── jobs ───────────────────────────────────────────────────────────────────


@dataclass
class Job:
    id: str
    kind: str
    cmd: list[str]
    log: Path
    cwd: str | None = None
    started: float = field(default_factory=time.time)
    ended: float | None = None
    state: str = "running"  # running, succeeded, failed, cancelled
    exit_code: int | None = None
    proc: subprocess.Popen | None = None
    on_done: Any = None
    pidfile: Path | None = None
    result: dict = field(default_factory=dict)


class Jobs:
    """Long-running optimizations: started, polled, cancelled."""

    def __init__(self, log_dir: Path | None = None) -> None:
        self._log_dir = log_dir
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()

    @property
    def log_dir(self) -> Path:
        """Read when first needed, so a ``.env`` loaded at startup applies."""
        return self._log_dir or Path(
            os.environ.get("X_FORGE_MCP_LOGS", Path.home() / ".cache" / "x-forge" / "mcp")
        )

    def start(self, kind: str, cmd: list[str], cwd: str | None = None, on_done=None) -> Job:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        job = Job(uuid.uuid4().hex[:12], kind, cmd, Path(), cwd, on_done=on_done)
        job.log = self.log_dir / f"{kind}-{job.id}.log"
        if _remote_prefix():
            job.pidfile = self.log_dir / f"{kind}-{job.id}.pid"
        try:
            logf = open(job.log, "w", buffering=1)
            # A new session so cancel can signal the agent, its builds and benchmarks together.
            job.proc = subprocess.Popen(
                _wrap(cmd, cwd, job.pidfile), cwd=None if _remote_prefix() else cwd,
                stdout=logf,
                stderr=subprocess.STDOUT, text=True, env=os.environ.copy(),
                start_new_session=True,
            )  # fmt: skip
        except OSError as exc:
            job.state, job.ended = "failed", time.time()
            job.result = {"error": str(exc)}
            self._jobs[job.id] = job
            return job
        with self._lock:
            self._jobs[job.id] = job
        threading.Thread(target=self._watch, args=(job, logf), daemon=True).start()
        return job

    def _watch(self, job: Job, logf) -> None:
        code = job.proc.wait()
        logf.close()
        job.exit_code = code
        result: dict = {}
        if job.on_done:  # collected before the state turns terminal, so a poller sees both
            try:
                result = job.on_done(job) or {}
            except Exception as exc:  # a broken collector must not hide the job's own state
                result = {"error": f"could not collect results: {exc}"}
        with self._lock:
            job.result, job.ended = result, time.time()
            if job.state != "cancelled":
                job.state = "succeeded" if code == 0 else "failed"

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> str:
        job = self.get(job_id)
        if job is None:
            return "unknown"
        with self._lock:
            if job.state != "running" or job.proc is None:
                return job.state
            job.state = "cancelled"
        _stop(
            job.proc, job.pidfile, grace=10
        )  # the agent and its workers run in their own sessions
        return "cancelled"

    def stop_all(self) -> None:
        """Cancel every running job: the server is going away and nothing would collect them."""
        for job in list(self._jobs.values()):
            self.cancel(job.id)

    def describe(self, job: Job) -> dict:
        end = job.ended or time.time()
        text = _read_suffix(job.log)
        return {
            "job_id": job.id, "kind": job.kind, "state": job.state, "exit_code": job.exit_code,
            "elapsed_s": round(end - job.started, 1), "log_file": str(job.log),
            "log_tail": _tail(text), "result": job.result or None,
        }  # fmt: skip


JOBS = Jobs()


# ── tools ──────────────────────────────────────────────────────────────────


def analyze_kernel(pytorch_file: str) -> dict:
    """AST analysis of a PyTorch reference: operations, fusion candidates, shapes."""
    return run_short([*SKILL, "analyze", pytorch_file])


def validate_kernel(kernel_file: str, dsl: str = "triton", stage: str | None = None) -> dict:
    """Static validation of a kernel file or directory against the DSL's rules."""
    return run_short([*SKILL, "validate", kernel_file, *_args(dsl=dsl, stage=stage)])


def benchmark_kernel(
    baseline: str,
    optimized: str,
    spec: str | None = None,
    reference: str | None = None,
    variant: str | None = None,
    dsl: str = "triton",
    device: str | None = None,
    baseline_us: float | None = None,
) -> dict:
    """Correctness and speedup of ``optimized`` against ``baseline``, on the device."""
    cmd = [*SKILL, "benchmark", baseline, optimized, "--builtin-benchmark",
           *_args(spec=spec, reference=reference, variant=variant, dsl=dsl, device=device,
                  baseline_us=baseline_us)]  # fmt: skip
    result = run_short(cmd)
    # Only the final ``Performance:`` line: an earlier ``Weighted: speedup=`` line is not the verdict.
    perf = re.findall(r"^Performance:.*?speedup=(none|[0-9.]+)", result["output"], re.M)
    result["speedup"] = float(perf[-1]) if perf and perf[-1] != "none" else None
    return result


def profile_model(model: str, framework: str, output: str, options: dict | None = None) -> dict:
    """Start the analysis half of ``x-forge run`` (``--analyze-only``): captures the model's
    run on the device and writes a manifest of its hottest kernels. A job, since it loads
    the model; poll with ``job_status``."""
    cmd = [*CLI, "run", "--analyze-only", "-o", output, "--framework", framework,
           "--model", model, *_args(**(options or {}))]  # fmt: skip
    return _start_model_job("profile_model", cmd, output)


def optimize_model(model: str, framework: str, output: str, options: dict | None = None) -> dict:
    """Start the end-to-end pipeline (``x-forge run``): capture, name, analyze, optimize
    each hot kernel, collect the winning patches. ``options`` maps ``x-forge run`` flags, with
    underscores, to values (``{"batch": 4, "input_len": 512, "engine": "copilot"}``)."""
    cmd = [*CLI, "run", "-o", output, "--framework", framework, "--model", model,
           *_args(**(options or {}))]  # fmt: skip
    return _start_model_job("optimize_model", cmd, output)


def _start_model_job(kind: str, cmd: list[str], output: str) -> dict:
    def done(job: Job) -> dict:
        out = Path(output)
        found = sorted(
            str(p) for pat in ("*.patch", "*.diff", "kernels.yaml", "capture.json", "analysis.json", "SUMMARY.md")
            for p in out.rglob(pat))  # fmt: skip
        return {"run_dir": str(out), "artifacts": found[:50]}

    return _started(JOBS.start(kind, cmd, on_done=done))


def optimize_kernel(
    input_file: str,
    name: str = "kernel",
    engine: str = "copilot",
    dsl: str = "triton",
    device: str | None = None,
    spec: str | None = None,
    reference: str | None = None,
    workspace: str | None = None,
    max_turns: int | None = None,
    max_trials: int | None = None,
    stages: str | None = None,
    target_dtype: str | None = None,
) -> dict:
    """Start optimizing a kernel. Returns a job id at once. ``engine`` is copilot, claude,
    codex, dspy or dspy-agent; with a workspace engine the agent runs headless
    (``--auto-launch``). On success the job's result holds the speedup, the optimized
    file and a unified diff against the input."""
    src = Path(input_file).resolve()
    ws = Path(workspace).resolve() if workspace else Path(
        JOBS.log_dir, f"ws-{uuid.uuid4().hex[:8]}")  # fmt: skip
    try:  # a SYCL or CUDA kernel is not a .py file, whatever the reference is
        ext = DSL(dsl).kernel_ext
    except ValueError:
        ext = src.suffix
    out = ws.with_name(ws.name + "-optimized" + ext) if not workspace else (
        ws / f"{name}_optimized{ext}")  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    workspace_engine = engine in ("claude", "codex", "copilot", "dspy-agent")
    cmd = [*CLI, "--engine", engine, "--input", str(src), "--name", name, "--output", str(out),
           *_args(dsl=dsl, device=device, spec=spec, reference=reference,
                  max_turns=max_turns, max_trials=max_trials, stages=stages,
                  target_dtype=target_dtype, workspace=str(ws) if workspace_engine else None,
                  auto_launch=workspace_engine and engine != "dspy-agent")]  # fmt: skip

    def done(job: Job) -> dict:
        return kernel_result(job, src, out)

    return _started(JOBS.start("optimize_kernel", cmd, on_done=done))


def kernel_result(job: Job, src: Path, out: Path) -> dict:
    """What an optimization job produced: the file, the diff and the speedup its log reports."""
    text = job.log.read_text(errors="replace") if job.log.is_file() else ""
    # The CLI's own closing line, at the start of a line: the log also holds the agent's output.
    speedup = re.findall(r"^Total Speedup:\s*([0-9.]+)x\s*$", text, re.M)
    result: dict[str, Any] = {
        "success": job.exit_code == 0,
        "speedup": float(speedup[-1]) if speedup else None,
    }
    # A file older than the job is a previous run's (a reused workspace), not this one's.
    if out.is_file() and src.is_file() and out.stat().st_mtime >= job.started - 1:
        result["optimized_file"] = str(out)
        result["patch"] = "".join(difflib.unified_diff(
            src.read_text().splitlines(True), out.read_text().splitlines(True),
            fromfile=f"a/{src.name}", tofile=f"b/{src.name}"))  # fmt: skip
        if out.suffix != src.suffix:  # keep the reference; the optimized source is a new file
            result["patch"] = "".join(difflib.unified_diff(
                [], out.read_text().splitlines(True),
                fromfile="/dev/null", tofile=f"b/{out.name}"))  # fmt: skip
    return result


def _started(job: Job) -> dict:
    return {"job_id": job.id, "state": job.state, "log_file": str(job.log)}


def job_status(job_id: str) -> dict:
    """State, elapsed time, log tail and (when done) the structured result of a job."""
    job = JOBS.get(job_id)
    return JOBS.describe(job) if job else {"error": f"unknown job {job_id!r}"}


def list_jobs() -> list[dict]:
    return [{"job_id": j.id, "kind": j.kind, "state": j.state}
            for j in list(JOBS._jobs.values())]  # fmt: skip


def cancel_job(job_id: str) -> dict:
    """Stop a running job and everything it started."""
    return {"job_id": job_id, "state": JOBS.cancel(job_id)}


def query_knowledge_base(
    query: str = "",
    dsl: str = "triton",
    device: str = "xpu",
    stage: str | None = None,
    limit: int = 10,
) -> dict:
    """Optimization patterns, constraints and examples from the hardware knowledge base
    whose text matches every word of ``query`` (empty: all), optionally for one stage."""
    from x_forge.config import get_config
    from x_forge.knowledge.loader import load_knowledge_base
    from x_forge.models import OptimizationStage

    cfg = get_config()
    kdir = Path(cfg.knowledge.knowledge_dir)
    if not kdir.is_dir():  # the default is relative to the client's working directory
        kdir = Path(__file__).resolve().parents[2] / "knowledge_base"
    kb = load_knowledge_base(kdir, dsl, device)
    words = query.lower().split()
    entries = []
    for entry in kb._entries.values():
        if stage and entry.stage.value != stage:
            continue
        hay = " ".join([entry.id, entry.name, entry.description, entry.rationale,
                        entry.pattern_before, entry.pattern_after, entry.notes,
                        " ".join(entry.applies_to)]).lower()  # fmt: skip
        if all(w in hay for w in words):
            entries.append({
                "id": entry.id, "name": entry.name, "stage": entry.stage.value,
                "description": entry.description, "rationale": entry.rationale,
                "expected_speedup": entry.expected_speedup,
                "before": entry.pattern_before, "after": entry.pattern_after,
            })  # fmt: skip
    stages = [stage] if stage else [s.value for s in OptimizationStage]
    found = {  # a constraint with no stage list comes back for every stage
        c.id: {"id": c.id, "name": c.name, "severity": c.severity, "description": c.description}
        for s in stages for c in kb.constraints_for_stage(OptimizationStage(s))
        if all(w in (c.name + " " + c.description).lower() for w in words)
    }  # fmt: skip
    constraints = list(found.values())
    return {"total_matches": len(entries), "patterns": entries[:limit],
            "constraints": constraints[:limit]}  # fmt: skip


TOOLS = (analyze_kernel, optimize_kernel, validate_kernel, benchmark_kernel, profile_model,
         optimize_model, query_knowledge_base, job_status, list_jobs, cancel_job)  # fmt: skip


def build_server():
    """The FastMCP server with every tool registered (needs the ``mcp`` extra)."""
    try:
        from mcp.server.mcpserver import MCPServer as Server  # mcp 2.x
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as Server  # mcp 1.x
        except ImportError as exc:
            raise SystemExit(
                "x-forge-mcp needs the MCP SDK: pip install 'x-forge[mcp]' (or pip install mcp)"
            ) from exc
    server = Server("x-forge")
    for tool in TOOLS:
        server.tool()(tool)
    return server


def main() -> int:
    from x_forge import load_env

    load_env()

    def _terminate(signum, _frame):
        raise SystemExit(128 + signum)

    # The client closing stdin ends run(); a TERM or HUP (the editor reloading) is turned into
    # the same exit. Jobs live in sessions of their own, so they are stopped on the way out.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(sig) is not signal.SIG_IGN:  # nohup: HUP stays ignored
            signal.signal(sig, _terminate)
    try:
        # stdout is the protocol; child tools' output never reaches it (captured or logged).
        build_server().run(transport=os.environ.get("X_FORGE_MCP_TRANSPORT", "stdio"))
    finally:
        JOBS.stop_all()
    return 0


if __name__ == "__main__":
    sys.exit(main())
