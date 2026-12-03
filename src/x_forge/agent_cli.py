"""Agent CLIs X-Forge can drive headless: how to start, resume and read each one.

Everything else -- the resume loop, the deadline, process-group cleanup, the answer file
and the gates -- is one implementation that only asks a backend for argv, env and what
its log says. Adding a CLI is adding a class here.

A one-shot call names its tools as a profile instead of assuming a default:
``{"read": True, "write": False, "shell": False, "network": False}``. The session runs in
a directory staged with its inputs; ``read`` and ``write`` are confined to it.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

READ_ONLY = {"read": True, "write": False, "shell": False, "network": False}


class AgentError(RuntimeError):
    pass


class Claude:
    name, binary, instructions = "claude", "claude", "CLAUDE.md"
    # How many times a kernel session that failed (not one that stopped) is resumed.
    retries = 0
    # Whether a kernel session is stopped at X_FORGE_AGENT_TIMEOUT; claude and codex are not,
    # unless that variable is set, as before.
    bounded = False

    def usage(self, text: str) -> dict:
        """What a session's log says it consumed; empty when this CLI does not say."""
        return {}

    def env(self, config) -> dict[str, str]:
        from x_forge.engines.claude_engine import claude_env

        return claude_env(config)

    def _stream(self, max_turns: int) -> list[str]:
        return ["--dangerously-skip-permissions", "--max-turns", str(max_turns),
                "--output-format", "stream-json", "--verbose"]  # fmt: skip

    def start(self, prompt: str, max_turns: int, config=None) -> list[str]:
        return [self.path(), "-p", prompt, *self._stream(max_turns)]

    def resume(self, session: str, prompt: str, max_turns: int, config=None) -> list[str]:
        return [self.path(), "--resume", session, "-p", prompt, *self._stream(max_turns)]

    def interactive(self, kernel_name: str) -> str:
        """The command a person runs in the workspace to start the loop."""
        return f"claude /optimize-kernel {kernel_name}"

    def task(self, workspace: Path, kernel_name: str) -> str:
        return f"/optimize-kernel {kernel_name}"

    def prepare(self, workspace: Path) -> None:
        """Make a generated workspace (CLAUDE.md, .claude/) readable by this CLI."""

    def oneshot(self, prompt: str, schema: Path, answer: Path, profile: dict, config=None):
        tools = (["Read", "Glob", "Grep"] if profile.get("read") else []) + (
            ["Write", "Edit"] if profile.get("write") else []) + (
            ["Bash"] if profile.get("shell") else []) + (
            ["WebFetch", "WebSearch"] if profile.get("network") else [])  # fmt: skip
        # --restricted confines file tools to the working directory; dontAsk refuses
        # anything not listed instead of waiting for a person.
        argv = [self.path(), "-p", prompt, "--restricted", "--strict-mcp-config",
                "--permission-mode", "dontAsk", "--tools", ",".join(tools),
                "--json-schema", schema.read_text(), "--output-format", "json"]  # fmt: skip
        if tools:
            argv += ["--allowedTools", *tools]
        return argv

    def oneshot_answer(self, stdout: str, answer: Path) -> dict:
        try:
            got = json.loads(stdout).get("structured_output")
        except (json.JSONDecodeError, AttributeError):
            got = None
        if not isinstance(got, dict):
            raise AgentError("claude gave no structured answer")
        return got

    def parse(self, text: str, returncode: int) -> tuple[str | None, bool, str]:
        """(session id, whether it failed rather than stopped, why) from a session's log."""
        result = {}
        for line in reversed(text.splitlines()):
            if '"type":"result"' in line or '"type": "result"' in line:
                try:
                    result = json.loads(line)
                except json.JSONDecodeError:
                    pass
                break
        sessions = re.findall(r'"session_id":\s*"([^"]+)"', text)
        failed = returncode != 0 and result.get("subtype") != "error_max_turns"
        why = result.get("result") or result.get("subtype") or f"exit {returncode}"
        return (sessions[-1] if sessions else None), failed, str(why)

    def auth_failed(self, line: str) -> bool:
        return '"api_retry"' in line and re.search(r'"error_status":\s*40[13]\b', line) is not None

    def path(self) -> str:
        found = shutil.which(self.binary)
        if not found:
            raise AgentError(f"no {self.binary!r} CLI on PATH")
        return found


class Codex(Claude):
    """OpenAI Codex CLI (``codex exec``). It has no turn limit (the deadline bounds a
    session), reads AGENTS.md, and reads files through its shell, so ``read`` is a
    read-only sandboxed shell."""

    name, binary, instructions = "codex", "codex", "AGENTS.md"
    _EXEC = ("--json", "--skip-git-repo-check")

    def env(self, config) -> dict[str, str]:
        env = os.environ.copy()
        if config is not None and config.llm.api_key:
            env.setdefault("CODEX_API_KEY", config.llm.api_key)
        return env

    def _endpoint(self, config) -> list[str]:
        if config is None:
            return []
        llm, out = config.llm, []
        if llm.api_base:
            out += ["-c", f"openai_base_url={json.dumps(llm.api_base)}"]
        if llm.model:
            out += ["-m", llm.model.split("/")[-1]]
        return out

    def start(self, prompt: str, max_turns: int, config=None) -> list[str]:
        return [self.path(), "exec", *self._EXEC, "--dangerously-bypass-approvals-and-sandbox",
                *self._endpoint(config), prompt]  # fmt: skip

    def resume(self, session: str, prompt: str, max_turns: int, config=None) -> list[str]:
        return [self.path(), "exec", *self._EXEC, "--dangerously-bypass-approvals-and-sandbox",
                *self._endpoint(config), "resume", session, prompt]  # fmt: skip

    def interactive(self, kernel_name: str) -> str:
        """The command a person runs in the workspace to start the loop."""
        return (f'codex "Follow .claude/commands/optimize-kernel.md with $ARGUMENTS = '
                f'{kernel_name}"')  # fmt: skip

    def task(self, workspace: Path, kernel_name: str) -> str:
        text = (workspace / ".claude" / "commands" / "optimize-kernel.md").read_text()
        return text.replace("$ARGUMENTS", kernel_name)

    def prepare(self, workspace: Path) -> None:
        """AGENTS.md from CLAUDE.md, and each ``.claude/agents/<name>.md`` as a codex agent
        (``.codex/agents/<name>.toml``); where it cannot dispatch one, it follows the file."""
        helpers = sorted((workspace / ".claude" / "agents").glob("*.md"))
        note = (
            (
                "The agents these instructions dispatch are defined in `.claude/agents/<name>.md`"
                f" ({', '.join(f.stem for f in helpers)}). Where you cannot dispatch one, read "
                "its file and carry it out yourself as one step, then continue.\n\n"
            )
            if helpers
            else ""
        )
        (workspace / "AGENTS.md").write_text(note + (workspace / "CLAUDE.md").read_text())
        out = workspace / ".codex" / "agents"
        for f in helpers:
            head, _, body = f.read_text().removeprefix("---\n").partition("\n---\n")
            meta = dict(ln.split(":", 1) for ln in head.splitlines() if ":" in ln)
            name = meta.get("name", f.stem).strip()
            desc = meta.get("description", "").strip().strip('"')
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{name}.toml").write_text(  # JSON strings are valid TOML basic strings
                f"name = {json.dumps(name)}\ndescription = {json.dumps(desc)}\n"
                f"developer_instructions = {json.dumps(body.strip())}\n"
            )

    def oneshot(self, prompt: str, schema: Path, answer: Path, profile: dict, config=None):
        shell = bool(profile.get("shell") or profile.get("read"))
        net = bool(profile.get("network"))
        argv = [self.path(), "exec", *self._EXEC, "--ephemeral", "--ignore-user-config",
                "--sandbox", "workspace-write" if profile.get("write") else "read-only",
                "-c", f"features.shell_tool={str(shell).lower()}",
                "-c", f"sandbox_workspace_write.network_access={str(net).lower()}",
                "-c", f"web_search={'live' if net else 'disabled'}",
                "--output-schema", str(schema), "-o", str(answer), *self._endpoint(config)]  # fmt: skip
        return [*argv, prompt]

    def oneshot_answer(self, stdout: str, answer: Path) -> dict:
        try:
            got = json.loads(answer.read_text())
        except (OSError, json.JSONDecodeError):
            got = None
        if not isinstance(got, dict):
            raise AgentError("codex gave no structured answer")
        return got

    def parse(self, text: str, returncode: int) -> tuple[str | None, bool, str]:
        sessions = re.findall(r'"thread_id":\s*"([^"]+)"', text)
        why = f"exit {returncode}"
        failed = returncode != 0
        for line in text.splitlines():
            if '"turn.failed"' in line or '"type":"error"' in line or '"type": "error"' in line:
                failed, why = True, line[:300]
        return (sessions[-1] if sessions else None), failed, why

    def auth_failed(self, line: str) -> bool:
        return ('"turn.failed"' in line or '"error"' in line) and re.search(
            r"\b40[13]\b|unauthori[sz]ed|forbidden|invalid api key", line, re.I) is not None  # fmt: skip


class Copilot(Codex):
    """GitHub Copilot CLI (``copilot -p``). It signs in with the user's Copilot account
    (``copilot login``, or ``COPILOT_GITHUB_TOKEN``/``GH_TOKEN``), so no LLM key is read
    from ``config.llm``. It reads AGENTS.md like codex. The model is
    ``X_FORGE_COPILOT_MODEL`` (else the account default); ``config.llm.model`` names a
    litellm model for another provider and is not passed."""

    name, binary = "copilot", "copilot"
    _STREAM = ("--output-format", "json", "--no-ask-user", "--no-auto-update")
    retries = int(os.environ.get("X_FORGE_COPILOT_RETRIES", 2))
    bounded = True

    def usage(self, text: str) -> dict:
        """Premium requests and durations, summed over the ``result`` event of each session
        in the log (a resumed run has one per attempt)."""
        total = {"sessions": 0, "premium_requests": 0, "api_ms": 0, "session_ms": 0}
        for line in text.splitlines():
            if not line.startswith('{"type":"result"'):
                continue
            try:
                use = json.loads(line).get("usage") or {}
            except json.JSONDecodeError:
                continue
            total["sessions"] += 1
            total["premium_requests"] += use.get("premiumRequests", 0)
            total["api_ms"] += use.get("totalApiDurationMs", 0)
            total["session_ms"] += use.get("sessionDurationMs", 0)
        return total if total["sessions"] else {}

    def env(self, config) -> dict[str, str]:
        return os.environ.copy()

    def _model(self) -> list[str]:
        model = os.environ.get("X_FORGE_COPILOT_MODEL")
        return ["--model", model] if model else []

    def _session(self, prompt: str, max_turns: int, *extra: str) -> list[str]:
        # --autopilot keeps the session going on its own, up to max_turns continuations.
        return [self.path(), "-p", prompt, *self._STREAM, "--allow-all", "--autopilot",
                "--max-autopilot-continues", str(max_turns), *self._model(), *extra]  # fmt: skip

    def start(self, prompt: str, max_turns: int, config=None) -> list[str]:
        return self._session(prompt, max_turns)

    def resume(self, session: str, prompt: str, max_turns: int, config=None) -> list[str]:
        return self._session(prompt, max_turns, f"--resume={session}")

    def interactive(self, kernel_name: str) -> str:
        return (f'copilot -i "Follow .claude/commands/optimize-kernel.md with $ARGUMENTS = '
                f'{kernel_name}"')  # fmt: skip

    def oneshot(self, prompt: str, schema: Path, answer: Path, profile: dict, config=None):
        # Copilot has no schema-constrained output: the schema rides in the prompt and the
        # last message is read back. Tools are granted by permission rule, nothing else.
        rules = {"read": "read", "write": "write", "shell": "shell", "network": "url"}
        full = (
            f"{prompt}\n\nReply with only one JSON object matching this JSON schema, "
            f"no prose and no code fence:\n{schema.read_text()}"
        )
        argv = [self.path(), "-p", full, *self._STREAM, "--no-custom-instructions",
                "--disable-builtin-mcps", *self._model()]  # fmt: skip
        for key, rule in rules.items():
            if profile.get(key):
                argv += [f"--allow-tool={rule}"]
        if profile.get("read"):
            argv += ["--add-dir", "."]
        return argv

    def oneshot_answer(self, stdout: str, answer: Path) -> dict:
        text = ""
        for line in stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "assistant.message":
                text = event.get("data", {}).get("content") or text
        start, end = text.find("{"), text.rfind("}")
        try:
            got = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            got = None
        if not isinstance(got, dict):
            raise AgentError("copilot gave no structured answer")
        return got

    def parse(self, text: str, returncode: int) -> tuple[str | None, bool, str]:
        sessions = re.findall(r'"sessionId":\s*"([^"]+)"', text)
        result = {}
        for line in reversed(text.splitlines()):
            if line.startswith('{"type":"result"'):
                try:
                    result = json.loads(line)
                except json.JSONDecodeError:
                    pass
                break
        code = result.get("exitCode", returncode)
        failed = returncode != 0 or code != 0
        return (sessions[-1] if sessions else None), failed, f"exit {code}"

    _AUTH = re.compile(
        r"\b40[13]\b|unauthori[sz]ed|not (logged|signed) in|copilot login"
        r"|no copilot (access|subscription)",
        re.I,
    )

    def auth_failed(self, line: str) -> bool:
        """A refusal: in a failed event's text, or in a line the CLI printed outside the JSON
        stream. A 401 in an answer, a tool's output or a duration says nothing about the key."""
        line = line.strip()
        try:
            event = json.loads(line) if line.startswith("{") else None
        except json.JSONDecodeError:
            event = None
        if event is None:
            return self._AUTH.search(line) is not None
        kind = str(event.get("type", ""))
        if "error" not in kind and not (kind == "result" and event.get("exitCode", 0) != 0):
            return False
        return any(self._AUTH.search(s) for s in _strings(event))


def _strings(node):
    """Every string in a parsed JSON value; numbers (a duration of 401 ms) are not text."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


BACKENDS = {b.name: b for b in (Claude(), Codex(), Copilot())}


def get(name: str | None = None) -> Claude:
    """The backend named, else ``X_FORGE_AGENT``, else claude."""
    name = name or os.environ.get("X_FORGE_AGENT") or "claude"
    if name not in BACKENDS:
        raise AgentError(f"unknown agent CLI {name!r} (one of {', '.join(BACKENDS)})")
    return BACKENDS[name]


def available() -> list[str]:
    return [n for n, b in BACKENDS.items() if shutil.which(b.binary)]
