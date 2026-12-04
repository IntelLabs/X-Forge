"""Claude Code engine: generates an agent-driven workspace for optimization."""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

from x_forge.agent_cli import bare
from x_forge.engines.base import BaseEngine
from x_forge.models import OptimizationResult, OptimizationStage
from x_forge.procs import kill_tree

logger = logging.getLogger(__name__)

LOG_NAME = "claude-session.log"
RESUME_PROMPT = (
    "The previous session stopped on an error before the task was done. Continue where it "
    "left off and finish the task."
)


def claude_env(config) -> dict[str, str]:
    """Environment for the CLI, mapped from ``config.llm``.

    The config names an endpoint the litellm way (``OPENAI_API_BASE`` and
    friends, which is what the DSPy engine wants); the CLI reads the
    ``ANTHROPIC_*`` spelling. Mapping here means one configured endpoint has
    two consumers and the key exists in no second place -- not in a file
    under the workspace, not in the rendered instructions, not in the log.
    """
    env = os.environ.copy()
    llm = config.llm
    if llm.api_base:
        env.setdefault("ANTHROPIC_BASE_URL", llm.api_base)
    if llm.api_key:
        env.setdefault("ANTHROPIC_AUTH_TOKEN", llm.api_key)
    if llm.model:
        env.setdefault("ANTHROPIC_MODEL", bare(llm.model))
    env.setdefault("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS", "1")
    # Headless claude stops a backgrounded command at its own ceiling, before a build or
    # the benchmark's watchdog (EXTERNAL_TIMEOUT per shape) can report; every session,
    # frontend or kernel, waits as long as an agent session may run.
    from x_forge.frontend.agent import TIMEOUT

    env.setdefault("CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS", str(TIMEOUT * 1000))
    return env


class ClaudeEngine(BaseEngine):
    """Generate a Claude Code workspace and optionally launch ``claude``.

    When ``auto_launch`` is set the loop runs itself: nobody is at the terminal,
    so what this returns is the only account of what happened. It therefore
    waits for the session, propagates its exit status, and keeps its output --
    a launcher that reports success it did not observe is worse than one that
    does not launch at all, because a stage downstream will consume it.
    """

    # A subclass that drives the workspace itself has nothing to hand to a person.
    always_launch = False
    log_name = LOG_NAME

    def optimize(
        self,
        kernel_code: str,
        reference_code: str = "",
        kernel_name: str | None = None,
        input_shapes: list[tuple[int, ...]] | None = None,
        spec_path: str | None = None,
        variant_type: str = "bench-gpu",
        target_dtype: str | None = None,
        rtol: float | None = None,
        atol: float | None = None,
        stages: list[OptimizationStage] | None = None,
    ) -> OptimizationResult:
        from x_forge.claude.generator import generate_workspace

        kernel_name = kernel_name or "kernel"
        workspace = Path(self.config.engine.workspace).resolve()
        workspace.mkdir(parents=True, exist_ok=True)

        generate_workspace(
            workspace=workspace,
            config=self.config,
            kernel_name=kernel_name,
            kernel_code=kernel_code,
            reference_code=reference_code,
            spec_path=spec_path,
            variant_type=variant_type,
            target_dtype=target_dtype,
        )
        self.backend.prepare(workspace)

        if not self.always_launch:
            print(f"\n{self.backend.name} workspace ready at: {workspace}")
            print("Run:")
            print(f"  cd {workspace}")
            print(f"  {self.backend.interactive(kernel_name, workspace)}")

        if not (self.always_launch or self.config.engine.auto_launch):
            # Nothing was attempted, so there is nothing to report as done.
            return OptimizationResult(
                kernel_name=kernel_name,
                original_code=kernel_code,
                success=True,
            )

        returncode, error = self._launch_claude(workspace, kernel_name)

        # With trials disabled there is no record of what the session did, so
        # its exit status is the only thing there is to report.
        observable = self.config.trial.enabled
        best = self._best_trial(workspace, kernel_name) if observable else None
        if returncode == 0 and observable and best is None:
            # The session ended cleanly having produced no correct, faster
            # trial -- a kernel that never built, or one that never beat its
            # baseline. Exiting zero is what the CLI does when it runs out of
            # things to say; it is not evidence that anything was optimized.
            error = (
                f"{self.backend.name} session completed but recorded no correct trial at or above "
                f"baseline for {kernel_name!r}; see {workspace / self.log_name}"
            )
            logger.error(error)

        return OptimizationResult(
            kernel_name=kernel_name,
            original_code=kernel_code,
            optimized_code=(best or {}).get("code"),
            # A multi-file winner is a directory with no single source to return.
            optimized_path=(best or {}).get("file_path"),
            total_speedup=(best or {}).get("speedup"),
            success=returncode == 0 and (best is not None or not observable),
            error_message=error,
        )

    def _trials_dir(self, workspace: Path) -> Path:
        trials_dir = Path(self.config.trial.trials_dir)
        return trials_dir if trials_dir.is_absolute() else workspace / trials_dir

    def _best_trial(self, workspace: Path, kernel_name: str) -> dict | None:
        """The best correct trial ``benchmark`` recorded, if any -- what
        ``finalize --require-measured`` would keep."""
        try:
            from x_forge.core.trial_manager import TrialManager

            mgr = TrialManager(self._trials_dir(workspace))
            if not mgr.exists(kernel_name):
                # A session that never ran `trial init` -- the caller is told
                # by the absent result, not by a warning about a missing file.
                logger.debug("No trial tree for %r in %s", kernel_name, workspace)
                return None
            best = mgr.best_measured(kernel_name)
        except Exception as exc:
            logger.warning("Could not read trial tree for %r: %s", kernel_name, exc)
            return None
        if best is None:
            return None
        if not mgr.keepable(best):
            # The best correct trial is slower than the baseline. finalize refuses
            # it, so handing it back here would ship what finalize would not.
            logger.error(
                "Best trial %s for %r is a regression (%sx); no kernel returned",
                best.get("id"),
                kernel_name,
                best.get("speedup"),
            )
            return None
        path = best.get("file_path")
        if path and Path(path).is_file():
            best["code"] = Path(path).read_text()
        return best

    def _run_session(self, cmd, workspace: Path, log, deadline: float) -> tuple[int, bool]:
        """Run ``cmd`` once, teeing its output to ``log`` and the terminal; ``(returncode,
        timed out)``. A timeout, or an interrupt, stops the whole tree below the agent: its
        builds and the benchmark workers that run in sessions of their own."""
        proc = subprocess.Popen(
            cmd, cwd=str(workspace), env=self._child_env(), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True,
        )  # fmt: skip
        assert proc.stdout is not None
        timer = threading.Timer(max(1.0, deadline - time.monotonic()), self._kill, (proc,))
        timer.start()
        # The agent is in a session of its own, so a TERM or HUP to X-Forge (timeout(1), a
        # scheduler, a parent's killpg) no longer reaches it: turn them into the same
        # unwinding as Ctrl+C, which stops its tree.
        restore = {}
        if threading.current_thread() is threading.main_thread():

            def _stop_session(signum, _frame):
                raise SystemExit(128 + signum)

            for sig in (signal.SIGTERM, signal.SIGHUP):
                if signal.getsignal(sig) is not signal.SIG_IGN:  # nohup: HUP stays ignored
                    restore[sig] = signal.signal(sig, _stop_session)
        try:
            for line in proc.stdout:
                # Teed rather than redirected: an unattended run needs the
                # file, and a watched one needs the terminal.
                print(line, end="")
                log.write(line)
            returncode = proc.wait()
        except BaseException:  # Ctrl+C reaches X-Forge, not the agent in its own session
            for sig in restore:  # a second signal must not cut the stop short
                signal.signal(sig, signal.SIG_IGN)
            kill_tree(proc.pid)
            proc.wait()
            raise
        finally:
            timer.cancel()
            for sig, handler in restore.items():
                signal.signal(sig, handler)
        return returncode, getattr(proc, "xf_timed_out", False)

    @staticmethod
    def _kill(proc) -> None:
        proc.xf_timed_out = True
        kill_tree(proc.pid)

    def _report_usage(self, workspace: Path, log_path: Path) -> None:
        """What the CLI says the session consumed, printed and kept as ``usage.json``."""
        try:
            used = self.backend.usage(log_path.read_text(errors="replace"))
        except OSError:
            return
        if used:
            (workspace / "usage.json").write_text(json.dumps(used, indent=2) + "\n")
            print(f"  usage: {json.dumps(used)}")

    @property
    def backend(self):
        """The agent CLI that drives the workspace: ``--engine codex`` is codex, else claude."""
        from x_forge import agent_cli as agents

        name = self.config.engine.engine.lower()
        return agents.get(name if name in agents.BACKENDS else "claude")

    def _child_env(self) -> dict[str, str]:
        return self.backend.env(self.config)

    def _launch_claude(self, workspace: Path, kernel_name: str) -> tuple[int, str | None]:
        """Run one headless agent session to completion.

        Returns ``(returncode, error_message)``.
        """
        from x_forge import agent_cli as agents

        backend = self.backend
        try:
            backend.path()
        except agents.AgentError:
            # An error, not a warning: auto_launch was asked for and did not
            # happen, and this is the failure a caller is least able to notice
            # on its own.
            msg = (
                f"'{backend.binary}' CLI not found in PATH; auto-launch requested but the "
                f"workspace at {workspace} was only generated, not optimized."
            )
            logger.error(msg)
            return 1, msg

        max_turns = self.config.engine.max_turns
        log_path = workspace / self.log_name
        cmd = backend.start(backend.task(workspace, kernel_name), max_turns, self.config,
                            backend.agent_args(workspace), agents.KERNEL_SESSION)  # fmt: skip

        print(f"\nLaunching {backend.name} in {workspace} (max {max_turns} turns)...")
        print(f"  session log: {log_path}")

        from x_forge.frontend.agent import TIMEOUT

        limited = backend.bounded or "X_FORGE_AGENT_TIMEOUT" in os.environ
        deadline = time.monotonic() + (TIMEOUT if limited else 10**9)
        returncode, attempt = 0, 0
        try:
            with open(log_path, "w", buffering=1) as log:
                while True:
                    start = log.tell()
                    returncode, timed_out = self._run_session(cmd, workspace, log, deadline)
                    if timed_out:
                        msg = f"{backend.name} session timed out after {TIMEOUT} s; see {log_path}"
                        logger.error(msg)
                        self._report_usage(workspace, log_path)
                        return 1, msg
                    if returncode == 0 or attempt >= backend.retries:
                        break
                    text = log_path.read_bytes()[start:].decode(errors="replace")
                    session, failed, why = backend.parse(text, returncode)
                    if not (failed and session) or any(
                        backend.auth_failed(ln) for ln in text.splitlines()
                    ):
                        break  # stopped, or refused: another attempt would not differ
                    attempt += 1
                    logger.warning("%s session failed (%s); resuming (%d/%d)", backend.name,
                                   why[:200], attempt, backend.retries)  # fmt: skip
                    time.sleep(min(60, 5 * attempt))
                    cmd = backend.resume(session, RESUME_PROMPT, max_turns, self.config)
        except OSError as exc:
            msg = f"could not run {backend.binary!r}: {exc}"
            logger.error(msg)
            return 1, msg
        self._report_usage(workspace, log_path)

        if returncode != 0:
            # A turn limit reached mid-search shows up here too. That is a
            # stopping condition like any other, and the caller is told which
            # by the session's own finalize summary, not by a raised limit.
            msg = f"{backend.name} session exited {returncode}; see {log_path}"
            logger.error(msg)
            return returncode, msg

        print(f"\n{backend.name} session finished. Log: {log_path}")
        return 0, None
