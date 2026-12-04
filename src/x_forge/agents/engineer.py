"""EngineerAgent -- a DSPy tool-calling agent driving a generated workspace.

This agent reads CLAUDE.md files as its instructions and works through
:mod:`x_forge.agents.workspace_tools`, so the only thing that differs between the two
engines is the model choosing the next action. Nothing here decides what is correct or
fast; the skills record that, and the engine reads it back from the trial tree.
"""

from __future__ import annotations

import logging
import re
import time

import dspy

logger = logging.getLogger(__name__)

# A provider's per-minute token limit is waited out, not ended on: these attempts in a row.
RATE_LIMIT_ATTEMPTS = 120
# An empty completion is asked again, this many times in a row, before it ends the session.
EMPTY_RESPONSE_ATTEMPTS = 4
# Added to the turn's input on such a retry: the same request tends to get the same reply.
EMPTY_NUDGE = (
    "Your previous reply was empty: no text and no tool call. Reply with exactly one tool "
    "call now; if the work is finished, call `submit` with the summary."
)
LENGTH_NUDGE = "It ran out of output tokens while thinking: think briefly, then act."
# Tool payloads are cut to this many characters once a provider's content filter fired.
FILTER_LIMIT = 200


def _filtered_view(messages: list, level: int) -> list:
    """*messages* shrunk for a content filter: older steps cut short (1), every step (2),
    then only the last few steps (3)."""
    if level <= 1:
        return [_compact_event(m, FILTER_LIMIT) for m in messages[:-2]] + messages[-2:]
    if level == 2:
        return [_compact_event(m, FILTER_LIMIT) for m in messages]
    return [_compact_event(m, FILTER_LIMIT) for m in messages[-4:]]


def _last_response() -> tuple[str, str | None]:
    """What the provider said about the last completion, and its finish reason."""
    try:
        r = dspy.settings.lm.history[-1]["response"]
        u = r.usage
        parts = [type(p).__name__ for p in r.message.parts]
        return (
            f"finish={r.finish_reason}, input_tokens={u.input_tokens}, "
            f"output_tokens={u.output_tokens}, reasoning_tokens={u.reasoning_tokens}, "
            f"parts={parts}",
            str(r.finish_reason),
        )
    except Exception:  # a diagnostic must not end the session
        return "no response details", None


# How the workspace's Claude Code vocabulary maps onto this agent's tools.
TOOL_MAPPING = """\
You are not running inside Claude Code; you have exactly these tools: list_files,
read_file, search, write_file, copy_file, edit_file and skill. Where the instructions
below say:
- run `x-forge-skill <args>` (directly or through the tool-runner agent): call
  skill(args="<args>") yourself, one at a time, and read its full output;
- Read / Glob / Grep / Write / Edit: use read_file / list_files / search / write_file /
  edit_file. Start a file from an existing one with copy_file and change it with
  edit_file; write_file is for new files;
- dispatch another agent (kernel-locator, workload-inspector, port-back): read its
  instructions in .claude/agents/<name>.md and do that work yourself with your tools.
CLAUDE.md and the task are already in these instructions; do not read them again.
Steps older than the last few are shown shortened; the files on disk are the full record.
Finish by calling submit."""


def _shorten(value, limit: int):
    text = value if isinstance(value, str) else str(value)
    if len(text) <= limit:
        return value
    return (
        f"{text[:limit]} ... [{len(text) - limit} chars elided from an earlier step; "
        "re-read the file or re-run the command if you need them]"
    )


def _compact_event(event: dict, limit: int) -> dict:
    """*event* with its tool arguments and results cut to *limit* characters each."""
    calls = event.get("tool_calls")
    if calls is None:
        return event
    shortened = [
        c.model_copy(update={"args": {k: _shorten(v, limit) for k, v in c.args.items()}})
        for c in calls.tool_calls
    ]
    results = calls.tool_call_results
    if results is not None:
        results = results.model_copy(
            update={
                "tool_call_results": [
                    r.model_copy(update={"value": _shorten(r.value, limit)})
                    for r in results.tool_call_results
                ]
            }
        )
    update = {"tool_calls": shortened, "tool_call_results": results}
    return {**event, "tool_calls": calls.model_copy(update=update)}


class _CompactHistory(dspy.Module):
    """What the model sees of the history: recent steps whole, older ones cut short.

    Every step re-sends the whole history, so a file written or read early is paid for
    on every later step. The workspace on disk is the state -- the trial tree, the
    files -- so an old step's payload can be re-read on demand instead. Older steps are
    compacted a block at a time, which keeps the prompt prefix stable between
    compactions for providers that cache it. The full history stays in the prediction.
    """

    def __init__(self, inner, keep: int = 6, block: int = 8, limit: int = 600):
        super().__init__()
        self.inner, self.keep, self.block, self.limit = inner, keep, block, limit
        # How far the history is shrunk since a content filter blocked a completion.
        self.filtered = 0

    @property
    def signature(self):
        # dspy >= 3.5's ReActV2 reads its predictor's signature.
        return self.inner.signature

    @signature.setter
    def signature(self, value):
        self.inner.signature = value

    def forward(self, history: dspy.History, **kwargs):
        messages = history.messages
        cut = max(0, len(messages) - self.keep) // self.block * self.block
        if self.filtered:
            history = dspy.History(messages=_filtered_view(messages, self.filtered))
        elif cut:
            history = dspy.History(
                messages=[_compact_event(m, self.limit) for m in messages[:cut]] + messages[cut:]
            )
        empty = 0
        for attempt in range(RATE_LIMIT_ATTEMPTS):
            try:
                return self.inner(history=history, **kwargs)
            except Exception as exc:
                text = str(exc)
                config = kwargs.get("config") or {}
                if "tool_choice" in config and "tool_choice" in text:
                    # Some models refuse a forced tool; the final turn then asks unforced.
                    kwargs["config"] = {k: v for k, v in config.items() if k != "tool_choice"}
                    continue
                if "empty or null response" in text and empty < EMPTY_RESPONSE_ATTEMPTS:
                    empty += 1
                    facts, finish = _last_response()
                    logger.warning("LLM returned nothing (%s); asking again (attempt %d)",
                                   facts, empty)  # fmt: skip
                    if "turn_budget" in kwargs and empty == 1:
                        nudge = EMPTY_NUDGE + (" " + LENGTH_NUDGE if finish == "length" else "")
                        kwargs["turn_budget"] = f"{kwargs['turn_budget']} {nudge}"
                    if finish == "content_filter" and messages:
                        # The same prompt is filtered again: take the likely trigger out of it.
                        self.filtered = min(self.filtered + 1, 3)
                        history = dspy.History(messages=_filtered_view(messages, self.filtered))
                        logger.warning("content filter: history shrunk to level %d", self.filtered)
                    time.sleep(5 * empty)
                    continue
                if "rate limit" not in text.lower() or attempt == RATE_LIMIT_ATTEMPTS - 1:
                    raise
                wait = re.search(r"wait (\d+) seconds", text)
                delay = int(wait.group(1)) + 1 if wait else 30
                logger.warning("LLM rate limit; waiting %ds (attempt %d)", delay, attempt + 1)
                time.sleep(delay)
        raise RuntimeError(f"no LLM attempt left after {RATE_LIMIT_ATTEMPTS}")


class EngineerSignature(dspy.Signature):
    """Engineer the fastest correct kernel for the goal, using only the tools."""

    goal: str = dspy.InputField(desc="What to achieve, and the task procedure to follow")
    workspace_brief: str = dspy.InputField(desc="Kernel name and the files in the workspace")
    summary: str = dspy.OutputField(
        desc="Best trial id and its measured speedup, what was tried, which stopping "
        "condition fired, and anything that could not be done"
    )


class EngineerAgent(dspy.Module):
    """``dspy.ReActV2`` over workspace tools."""

    def __init__(
        self,
        tools: list,
        instructions: str,
        max_iters: int = 80,
        unfinished=None,
        resumes: int = 2,
    ):
        """*unfinished* returns why the session is not done yet, or ``None`` if it is.

        It is asked after every submit, from the evidence on disk rather than from the
        model's own account. While it names a reason and steps remain, the session is
        resumed with that reason, at most *resumes* times.
        """
        super().__init__()
        self.max_iters, self.unfinished, self.resumes = max_iters, unfinished, resumes
        signature = EngineerSignature.with_instructions(
            f"{EngineerSignature.instructions}\n\n{TOOL_MAPPING}\n\n{instructions}"
        )
        self.loop = dspy.ReActV2(signature=signature, tools=tools, max_iters=max_iters)
        self.loop.react = _CompactHistory(self.loop.react)

    def forward(self, goal: str, workspace_brief: str) -> dspy.Prediction:
        result = self.loop(goal=goal, workspace_brief=workspace_brief)
        for _ in range(self.resumes if self.unfinished else 0):
            remaining = self.max_iters - len(result.history.messages)
            reason = self.unfinished()
            submitted = result.termination_reason in ("submit", "forced_submit")
            if reason is None or remaining <= 0 or not submitted:
                break
            logger.info("EngineerAgent resumed: %s", reason)
            result = self.loop(
                history=result.history,
                max_iters=remaining,
                goal=(
                    f"Not done: {reason} You have {remaining} steps left. Read the last "
                    "error, fix the file that caused it and continue the workflow. Submit "
                    "again only on a halting verdict CLAUDE.md names, or when the trial "
                    "loop's stopping conditions are met."
                ),
                workspace_brief="(unchanged)",
            )
        termination = getattr(result, "termination_reason", None)
        if termination:
            logger.info("EngineerAgent termination_reason: %s", termination)
        return result
