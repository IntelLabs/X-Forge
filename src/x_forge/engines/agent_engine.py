"""DSPy agent engine: reusing Claude workspace, driven by a DSPy tool-calling agent."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import dspy
from dspy.utils.callback import BaseCallback

from x_forge.engines.claude_engine import ClaudeEngine

logger = logging.getLogger(__name__)

LOG_NAME = "agent-session.log"
# Trials in a row after the best one, none measured faster, that end a search early -- when at
# least one of them left the best trial's branch.
PLATEAU = 3
# Verdicts CLAUDE.md answers with "STOP and report": the gate can no longer judge a trial.
HALTING = frozenset({"BAD_CONFIGURATION", "NO_BENCHMARK_CONFIGURED", "NO_CALIBRATION",
                     "EXTERNAL_ERROR"})  # fmt: skip


def _open_items_text(items: list[dict]) -> str:
    """What to do about the plan's open items, most urgent first."""
    parts = []
    slower = [i for i in items if i["status"] == "slower"]
    if slower:
        parts.append(
            "These plan items were tried and are slower than the trial the item started "
            "from, so they are not done: "
            + "; ".join(f"{i['id']} ({', '.join(i['trials'])}): {i['text']}" for i in slower)
            + ". Revise each on the same plan item (`--plan-item <id>`). Where the trial put "
            "items in vector lanes with `omp simd` lane loops or left vectorization to the "
            "compiler, write the same structure with the target ISA's intrinsics (AVX-512 on "
            "a CPU that has it: masks for the branches, in-register transposes, explicit FMAs) "
            "before moving on: compilers do not vectorize branchy or gather-heavy lane loops "
            "well. Where it already uses intrinsics, find out why it is slower -- how often "
            "lanes disagree and fall back to scalar code, gathers, spills in the assembly -- "
            "and fix that."
        )
    failing = [i["id"] for i in items if i["status"] == "failing"]
    if failing:
        parts.append(
            f"Every measured trial of {', '.join(failing)} failed: fix the build or the "
            "result on the same plan item."
        )
    pending = [i["id"] for i in items if i["status"] == "pending"]
    if pending:
        parts.append(f"Benchmark the saved trials of {', '.join(pending)}.")
    untried = [i for i in items if i["status"] == "untried"]
    if untried:
        parts.append(
            "These plan items have no trial yet: "
            + "; ".join(f"{i['id']}: {i['text']}" for i in untried)
            + ". Implement the most promising of them (`trial save ... --plan-item <id>`)."
        )
    return " ".join(parts)


class _ToolTrace(BaseCallback):
    """Print each tool call as it happens -- an unattended run's only live view -- and keep
    the halting verdict of the latest tool output that gave a verdict."""

    def __init__(self, log):
        self.log = log
        self.calls: dict[str, str] = {}
        self.halted: str | None = None

    def on_tool_start(self, call_id, instance, inputs):
        name = getattr(instance, "name", "tool")
        args = json.dumps(inputs.get("kwargs", inputs), default=str)
        self.calls[call_id] = name
        self._emit(f">>> {name} {args[:300]}")

    def on_tool_end(self, call_id, outputs, exception=None):
        name = self.calls.pop(call_id, "tool")
        text = f"!!! {exception}" if exception is not None else str(outputs)
        self._emit(f"<<< {name}: {text[:600]}")
        if verdicts := re.findall(r"^VERDICT: (\w+)", text, re.MULTILINE):
            self.halted = next((v for v in verdicts if v in HALTING), None)

    def _emit(self, line):
        print(line, flush=True)
        self.log.write(line + "\n")


class AgentEngine(ClaudeEngine):
    """Generate the Claude workspace and run :class:`EngineerAgent` in it."""

    always_launch = True
    log_name = LOG_NAME

    def _launch_claude(self, workspace: Path, kernel_name: str) -> tuple[int, str | None]:
        from x_forge.agents.engineer import EngineerAgent
        from x_forge.agents.workspace_tools import WorkspacePolicy, make_workspace_tools
        from x_forge.cli import _setup_dspy
        from x_forge.core.lessons import load_lessons_log
        from x_forge.knowledge.loader import _collect_yaml_files

        _setup_dspy(self.config)
        external = self.config.external
        lessons = load_lessons_log(external.lessons, kernel_name)
        policy = WorkspacePolicy.for_workspace(
            workspace,
            kernel_repo=external.kernel_repo,
            integration_repos=external.integration_repos,
            lessons_file=lessons.own_file if lessons else None,
            given=("CLAUDE.md", ".claude/commands/optimize-kernel.md"),
        )
        instructions = (workspace / "CLAUDE.md").read_text()
        task = (workspace / ".claude" / "commands" / "optimize-kernel.md").read_text()
        task = task.replace("$ARGUMENTS", kernel_name)
        files = sorted(
            str(p.relative_to(workspace)) for p in (workspace / "test_kernels").glob("*")
        )
        kb_root = workspace / "knowledge_base"
        device = self.config.device_config
        # Inlined: agents given only the paths did not read them.
        kb = "".join(
            f"\n## knowledge_base/{p.relative_to(kb_root)}\n```yaml\n{p.read_text()}```\n"
            for p in _collect_yaml_files(kb_root, device.dsl, device.device)
        )
        if kb:
            instructions += (
                f"\n\n# KNOWLEDGE BASE ({device.dsl}/{device.device})\n"
                "Already read for you; do not read these files again."
                + (
                    " Your plan (`trial plan`) lists, step by step, the entries here that fit "
                    "this kernel, most promising first; each trial implements one plan item, and "
                    "its strategy names the entry's id."
                    if self.config.trial.require_plan
                    else ""
                )
                + "\n"
                + kb
            )
        brief = "\n".join(
            [
                f"kernel_name: {kernel_name}",
                f"test_kernels: {', '.join(files) or '(empty)'}",
                f"kernel_repo (read-only): {external.kernel_repo or 'none'}",
                f"lessons file (yours to append to): {lessons.own_file if lessons else 'none'}",
            ]
        )

        log_path = workspace / self.log_name
        max_iters = self.config.engine.max_turns
        print(f"\nRunning DSPy agent in {workspace} (max {max_iters} steps)...")
        print(f"  session log: {log_path}")
        with open(log_path, "w", buffering=1) as log:
            trace = _ToolTrace(log)
            agent = EngineerAgent(
                make_workspace_tools(policy),
                instructions,
                max_iters,
                unfinished=lambda: self._unfinished(workspace, kernel_name, trace.halted),
                resumes=self.config.trial.max_trials,
            )
            try:
                with dspy.context(callbacks=[trace]), dspy.track_usage() as usage:
                    result = agent(goal=task, workspace_brief=brief)
            except Exception as exc:
                msg = f"DSPy agent failed: {exc}; see {log_path}"
                log.write(msg + "\n")
                logger.error(msg)
                return 1, msg
            log.write(f"\ntermination_reason: {getattr(result, 'termination_reason', None)}\n")
            log.write(f"usage: {json.dumps(usage.get_total_tokens(), default=str)}\n")
            log.write(f"summary:\n{getattr(result, 'summary', '')}\n")
        print(f"\nAgent summary:\n{getattr(result, 'summary', '')}")
        return 0, None

    def _unfinished(
        self, workspace: Path, kernel_name: str, halted: str | None = None
    ) -> str | None:
        """Why a session that submitted is not done, from the trial tree: nothing but the
        baseline measured, or neither max_trials nor a plateau across branches reached.
        None after a halting verdict (*halted*), and when the last resume saved no trial."""
        from x_forge.core.trial_manager import TrialManager

        if halted:
            logger.info("not resumed: the last verdict was %s (STOP and report)", halted)
            return None
        mgr = TrialManager(self._trials_dir(workspace))
        saved = mgr.progress(kernel_name)[0] if mgr.exists(kernel_name) else 0
        reason = self._why_unfinished(mgr, kernel_name)
        if reason is None:
            return None
        if saved == getattr(self, "_saved_at_resume", None):
            logger.info("not resumed: the last resume saved no trial (%d saved)", saved)
            return None
        self._saved_at_resume = saved
        return reason

    def _why_unfinished(self, mgr, kernel_name: str) -> str | None:
        if not mgr.exists(kernel_name):
            return "the trial tree was never initialized (`trial init`)."
        if mgr.plan_missing(kernel_name):
            return (
                f"no plan is written, and `trial save` refuses every trial until one is: run "
                f'`trial plan {kernel_name} --item "<id>: <step>" ...` with one item per step '
                "of each knowledge-base entry that fits this kernel, most promising first."
            )
        if not mgr.has_measured_attempt(kernel_name):
            return (
                "no trial other than a copy of the baseline has a correct result recorded by "
                "`benchmark --trial-id` yet. A failed profile is not a halting verdict."
            )
        saved, stale = mgr.progress(kernel_name)
        budget = self.config.trial.max_trials
        if saved >= budget:
            return None
        if open_items := mgr.open_plan_items(kernel_name):
            return f"{saved} of max_trials={budget} trials are used. " + _open_items_text(
                open_items
            )
        if stale < PLATEAU:
            return (
                f"{saved} of max_trials={budget} trials are used and the last {stale} after "
                f"the best brought no measured improvement, so no stopping condition has "
                f"fired (a plateau is {PLATEAU} trials in a row without one). Take the next "
                "idea from the knowledge base for this kernel's regime -- data layout, "
                "algorithm, vectorization, memory traffic -- as a new trial."
            )
        if mgr.stale_off_best_branch(kernel_name) == 0:
            return (
                f"the last {stale} trials all built on the best one and none beat it. That is "
                "one branch running out, not the search: a plateau needs a fundamentally "
                f"different approach to have failed too, and {budget - saved} trials remain. "
                "Take the most promising structural idea that no trial has tried yet -- first "
                "the ones your trial strategies and lessons list as not tried, then an entry "
                "of the knowledge base for this kernel's shape that no strategy names -- "
                + (
                    "add it to the plan (`trial plan --item`) and "
                    if self.config.trial.require_plan
                    else ""
                )
                + "implement it. A schedule, thread-count, tile-size or prefetch-distance "
                "change does not count."
            )
        return None
