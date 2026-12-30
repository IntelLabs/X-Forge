"""
PlannerAgent - LLM-based stage ordering for the optimization pipeline.

Given the detected issues and available stages, produces an optimal ordered
list of stages to apply, with reasoning.  Falls back to DEFAULT_STAGE_ORDER
(filtered to needed stages) if the LLM call fails or produces invalid output.

At a plateau, and before a stop below the target, ``PlateauBreaker`` asks the planner a
fixed bank of questions, each to be answered with a measurement, before more of the same
kind is tried (after "Ask, Don't Equip", arXiv 2611.03517).
"""

from __future__ import annotations

import json
import logging

import dspy

from x_forge.config import OptimizationConfig
from x_forge.models import IssueType, KernelAnalysis, OptimizationStage, StageResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default ordering — used as fallback and as the "safe baseline" description
# shown to the planner so it knows what it is overriding.
# ---------------------------------------------------------------------------

DEFAULT_STAGE_ORDER: list[OptimizationStage] = [
    OptimizationStage.ALGORITHMIC,
    OptimizationStage.DISCOVERY,
    OptimizationStage.DTYPE_FIX,
    OptimizationStage.FUSION,
    OptimizationStage.MEMORY_ACCESS,
    OptimizationStage.TENSOR_DESCRIPTORS,
    OptimizationStage.PERSISTENT_KERNEL,
    OptimizationStage.DEVICE_SPECIFIC,
    OptimizationStage.AUTOTUNING,
]

# ---------------------------------------------------------------------------
# Stage dependency rules — hard constraints the planner must respect.
# These are enforced in _validate_and_fix() regardless of what the LLM returns.
# ---------------------------------------------------------------------------

# (before, after): before must appear before after if both are present
_HARD_DEPENDENCIES: list[tuple[OptimizationStage, OptimizationStage]] = [
    (OptimizationStage.ALGORITHMIC, OptimizationStage.FUSION),
    (OptimizationStage.ALGORITHMIC, OptimizationStage.DTYPE_FIX),
    (OptimizationStage.DISCOVERY, OptimizationStage.DTYPE_FIX),
    (OptimizationStage.DISCOVERY, OptimizationStage.FUSION),
    (OptimizationStage.DTYPE_FIX, OptimizationStage.FUSION),
    (OptimizationStage.MEMORY_ACCESS, OptimizationStage.TENSOR_DESCRIPTORS),
    (OptimizationStage.FUSION, OptimizationStage.DEVICE_SPECIFIC),
    (OptimizationStage.TENSOR_DESCRIPTORS, OptimizationStage.DEVICE_SPECIFIC),
    (OptimizationStage.DEVICE_SPECIFIC, OptimizationStage.AUTOTUNING),
]

# ---------------------------------------------------------------------------
# Plateaus and stops below the target. The thresholds are OptimizationConfig's.
# ---------------------------------------------------------------------------

# What the planner answers, each with the measurement that settles it: questions that
# move the work to another layer or reject a claimed limit.
PLATEAU_QUESTIONS: tuple[str, ...] = (
    "From the bytes the kernel must read and write and its measured time: how much of the "
    "time is not explained by its bytes or its arithmetic, and which part of the kernel "
    "holds it? Name the measurement.",
    "Is the gap in kernel time or outside the kernel (launches, host work, allocations, "
    "conversions and syncs between kernels)? Give the measured split, not an estimate.",
    "Does the code run the path the plan believes it does (data type, tile sizes, fused "
    "form), or an older path that a stale switch, default or condition keeps? Show it "
    "from the code or a profile.",
    "Which structural change would remove the largest unexplained part: fewer launches, "
    "one fused kernel, another algorithm, another data type or layout (fewer bytes), a "
    "persistent kernel? If its stage is not in the list, add it, ranked by the time it "
    "removes.",
    "Which limits do the records claim (a stage that 'cannot' gain, a kernel 'at its "
    "bound')? For each, what measurement shows it?",
    "Are the recent gains larger than the run-to-run noise of the measurements?",
    "Where the reference or a baseline is faster: what does it do differently (bytes, "
    "launches, syncs, formats) that the list does not?",
)

_STOP_BELOW_TARGET = (
    "the stage list ran out below the target: a stop there needs a limit shown by a "
    'measurement (answer "limit") or the stages that the answers lead to'
)


# ---------------------------------------------------------------------------
# DSPy Signatures
# ---------------------------------------------------------------------------


class PlanningSignature(dspy.Signature):
    """Determine the optimal order to apply optimization stages to a GPU kernel."""

    available_stages: str = dspy.InputField(
        desc="JSON object mapping stage_name → [issue_type, ...] for stages with detected issues."
    )
    issue_summary: str = dspy.InputField(
        desc="Summary of detected issues with severities and descriptions."
    )
    kernel_context: str = dspy.InputField(
        desc="Brief description of what the kernel does, input shapes, and compute characteristics."
    )

    ordered_stages: list[str] = dspy.OutputField(
        desc='Ordered list of stage names to apply, e.g. ["algorithmic", "dtype_fix"]. '
        "Must be a subset of available_stages keys. Most impactful stages first."
    )
    rationale: str = dspy.OutputField(
        desc="Explanation of why this order was chosen, referencing the specific issues found."
    )


class PlateauSignature(dspy.Signature):
    """Answer the questions with measurements, then decide which stages to apply next."""

    because: str = dspy.InputField(desc="Why the questions are asked now.")
    questions: str = dspy.InputField(desc="Numbered questions to answer, one answer each.")
    history: str = dspy.InputField(
        desc="JSON list of the stages run so far: id, stage, success, measured, "
        "speedup (over the original, after the stage), ms (after the stage), the changes "
        "the stage made and its error, if any."
    )
    original_ms: str = dspy.InputField(
        desc="Time of the original kernel in ms, against which each speedup is taken; empty "
        "when it was not timed."
    )
    earlier_rounds: str = dspy.InputField(
        desc="JSON list of the earlier rounds of these questions in this run: why they were "
        "asked, the answers, any limit claimed and why it was refused. Empty list at the first."
    )
    remaining_stages: str = dspy.InputField(desc="JSON list of the stages still to apply.")
    available_stages: str = dspy.InputField(
        desc="JSON object mapping stage_name → [issue_type, ...] for stages that may be "
        "ordered or added now."
    )
    issue_summary: str = dspy.InputField(desc="Summary of the issues detected in the current code.")
    kernel_context: str = dspy.InputField(
        desc="Brief description of what the kernel does, input shapes, and compute characteristics."
    )
    current_code: str = dspy.InputField(desc="The kernel code as it stands now.")
    reference_code: str = dspy.InputField(
        desc="The reference implementation the kernel is checked against; empty when none."
    )
    profile: str = dspy.InputField(
        desc="The latest profiler report of the current code; empty when none was taken."
    )

    answers: list[dict] = dspy.OutputField(
        desc='One per question: {"question": <number>, "answer": "...", "measured_by": '
        '"<id from history, or what was measured>"}. Empty measured_by marks a guess.'
    )
    ordered_stages: list[str] = dspy.OutputField(
        desc="Stage names to apply next, in order. Must be a subset of available_stages keys."
    )
    limit: dict = dspy.OutputField(
        desc='{} unless the answers show that no stage left can gain; then {"why": "...", '
        '"measured_by": "<id of a measured stage from history>"}.'
    )
    rationale: str = dspy.OutputField(desc="What the answers change in the list, and why.")


# ---------------------------------------------------------------------------
# PlannerAgent
# ---------------------------------------------------------------------------


class PlannerAgent:
    """LLM-based stage ordering. Falls back to default order on any failure."""

    def __init__(self, extra_instructions: str = "") -> None:
        sig = PlanningSignature
        # Inject planning guidance from template
        try:
            from x_forge.config import get_config
            from x_forge.prompts import render_signature_instructions

            cfg = get_config()
            template_text = render_signature_instructions(
                "planning_signature",
                device_description=cfg.device_config.device,
            )
            sig = sig.append_instructions(template_text)
        except Exception as e:
            logger.debug("Planning template render failed: %s", e)
        if extra_instructions:
            sig = sig.append_instructions(extra_instructions)
        self.predictor = dspy.Predict(sig)
        self._rethink_predictor = None  # built on first use

    def plan(
        self,
        stages_needed: dict[OptimizationStage, list[str]],
        analysis: KernelAnalysis,
        input_shapes: list | None = None,
        flop: float | None = None,
    ) -> list[OptimizationStage]:
        """
        Return an ordered list of stages to apply.

        stages_needed: {stage: [issue_type_values]} — only stages with issues.
        Falls back to default ordering (filtered to needed stages) on failure.
        """
        if not stages_needed:
            return []

        # Always fall back to default if only one stage needed — no ordering decision
        if len(stages_needed) == 1:
            return list(stages_needed.keys())

        fallback = _default_filtered(stages_needed)

        try:
            available_str = _format_available(stages_needed)
            issue_summary = _format_issue_summary(analysis)
            kernel_ctx = _format_kernel_context(analysis, input_shapes, flop)

            result = self.predictor(
                available_stages=available_str,
                issue_summary=issue_summary,
                kernel_context=kernel_ctx,
            )

            ordered = _parse_and_validate(result.ordered_stages, stages_needed, fallback)

            logger.info("Stage order (agent): %s", [s.value for s in ordered])
            logger.info("Planner rationale: %s", result.rationale[:300] if result.rationale else "")

            return ordered

        except Exception as e:
            logger.warning("PlannerAgent failed (%s) — using default stage order", e)
            return fallback

    def rethink(
        self,
        because: str,
        history: list[dict],
        remaining: list[OptimizationStage],
        available: dict[OptimizationStage, list[str]],
        analysis: KernelAnalysis,
        input_shapes: list | None = None,
        flop: float | None = None,
        code: str = "",
        reference_code: str = "",
        profile: str = "",
        original_ms: float | None = None,
        earlier: list[dict] | None = None,
    ) -> dict | None:
        """
        Ask PLATEAU_QUESTIONS about the run so far.

        Returns {"answers", "ordered_stages", "limit", "rationale"} as the LLM gave
        them, or None if the call fails.
        """
        try:
            if self._rethink_predictor is None:
                from x_forge.prompts import render_signature_instructions

                self._rethink_predictor = dspy.Predict(
                    PlateauSignature.append_instructions(
                        render_signature_instructions("plateau_signature")
                    )
                )
            result = self._rethink_predictor(
                because=because,
                questions="\n".join(f"{i}. {q}" for i, q in enumerate(PLATEAU_QUESTIONS, 1)),
                history=json.dumps(history, indent=2),
                original_ms="" if original_ms is None else f"{original_ms:.4g}",
                earlier_rounds=json.dumps(earlier or [], indent=2, default=str),
                remaining_stages=json.dumps([s.value for s in remaining]),
                available_stages=_format_available(available),
                issue_summary=_format_issue_summary(analysis),
                kernel_context=_format_kernel_context(analysis, input_shapes, flop),
                current_code=code,
                reference_code=reference_code,
                profile=profile,
            )
            logger.info("Planner rationale: %s", result.rationale[:300] if result.rationale else "")
            return {
                "answers": result.answers or [],
                "ordered_stages": result.ordered_stages or [],
                "limit": result.limit or {},
                "rationale": result.rationale or "",
            }
        except Exception as e:
            logger.warning("PlannerAgent failed to answer the plateau questions (%s)", e)
            return None


# ---------------------------------------------------------------------------
# PlateauBreaker
# ---------------------------------------------------------------------------


class PlateauBreaker:
    """Detects a plateau of the stage loop and challenges a stop below the target."""

    def __init__(
        self,
        planner,
        target: float,
        plateau_stages: int = OptimizationConfig.plateau_stages,
        plateau_gain: float = OptimizationConfig.plateau_gain,
        challenges: int = OptimizationConfig.plateau_challenges,
        original_ms: float | None = None,
    ) -> None:
        self.planner = planner
        self.original_ms = original_ms
        self.target = target
        self.plateau_stages = max(1, int(plateau_stages))
        self.plateau_gain = plateau_gain
        self.challenges = int(challenges)
        self.history: list[dict] = []  # one entry per stage run
        self.rounds: list[dict] = []  # one entry per time the questions were asked
        self.limit: dict | None = None  # an accepted limit: the run may stop below the target
        self.challenged = 0
        self._asked_at = 0

    def record(self, stage: OptimizationStage, result: StageResult, speedup: float | None) -> None:
        """Record a stage that ran; ``speedup`` is the total over the original so far."""
        after = result.metrics_after or {}
        ms = after.get("execution_time_ms")
        if ms is None and after.get("time_us") is not None:  # what the optimizers report
            ms = after["time_us"] / 1000.0
        timed = result.speedup or ms
        entry = {
            "id": f"{len(self.history) + 1}:{stage.value}",
            "stage": stage.value,
            "success": result.success,
            "measured": bool(result.success and timed),
            "speedup": speedup,
            "ms": ms,
            "changes": list(result.changes_made or []),
        }
        if result.error_message:
            entry["error"] = result.error_message
        self.history.append(entry)

    def plateaued(self) -> str | None:
        """
        Why the last stages are a plateau: over ``plateau_stages`` stages since the
        questions were last asked the speedup rose by less than ``plateau_gain`` of
        itself, below the target. None otherwise, or where there is no measurement.
        """
        n = self.plateau_stages
        if self.plateau_gain <= 0 or len(self.history) - self._asked_at < n:
            return None
        base = self.history[-n - 1]["speedup"] if len(self.history) > n else 1.0
        last = [h["speedup"] for h in self.history[-n:]]
        if not base or any(v is None for v in last) or max(last) >= self.target:
            return None
        rose = (max(last) - base) / base
        if rose >= self.plateau_gain:
            return None
        return (
            f"over the last {n} stages the speedup went from {base:.3f}x to "
            f"{max(last):.3f}x ({100 * rose:+.1f}%), below the target {self.target:g}x"
        )

    def after_stage(
        self,
        queue: list[OptimizationStage],
        available: dict[OptimizationStage, list[str]],
        analysis: KernelAnalysis,
        **context,
    ) -> list[OptimizationStage]:
        """The stages to apply next: ``queue``, looked at again if the run is at a plateau."""
        if not queue:
            return queue
        flat = self.plateaued()
        if not flat:
            return queue
        return self.ask(f"a plateau: {flat}", queue, available, analysis, **context)

    def challenge(
        self,
        available: dict[OptimizationStage, list[str]],
        analysis: KernelAnalysis,
        **context,
    ) -> list[OptimizationStage]:
        """
        A stop with no stage left, answered with the questions while the run is below
        the target, no limit is shown and ``challenges`` allow. Returns the stages to
        go on with; empty means the stop stands.
        """
        speedup = self.history[-1]["speedup"] if self.history else None
        if speedup is None or speedup >= self.target:
            return []
        # Asked again until a stage is proposed, a limit is shown or the challenges are
        # spent; each ask sees the earlier rounds, a refused limit with its reason included.
        while self.challenged < self.challenges and not self.limit:
            self.challenged += 1
            queue = self.ask(_STOP_BELOW_TARGET, [], available, analysis, retry=True, **context)
            if queue:
                return queue
        return []

    def ask(
        self,
        because: str,
        queue: list[OptimizationStage],
        available: dict[OptimizationStage, list[str]],
        analysis: KernelAnalysis,
        retry: bool = False,
        **context,
    ) -> list[OptimizationStage]:
        """
        Ask the questions and return the stages to apply next. The planner may reorder
        ``queue`` and add a stage with an issue that was not tried yet; with ``retry``
        also one that was. The answers and any claimed limit are kept in ``rounds``.
        """
        tried = {h["stage"] for h in self.history}
        allowed = {s: v for s, v in available.items() if retry or s.value not in tried}
        for s in queue:
            allowed.setdefault(s, available.get(s, []))
        self._asked_at = len(self.history)

        logger.info("Asking the plateau questions (%s)", because)
        got = self.planner.rethink(
            because=because,
            original_ms=self.original_ms,
            earlier=list(self.rounds),
            history=self.history,
            remaining=queue,
            available=allowed,
            analysis=analysis,
            **context,
        )
        got = got or {}
        new_queue = list(queue)
        if got.get("ordered_stages") and allowed:
            new_queue = _parse_and_validate(got["ordered_stages"], allowed, list(queue))

        entry = {
            "because": because,
            "answers": got.get("answers") or [],
            "changed": new_queue != queue,
        }
        limit = got.get("limit")
        if isinstance(limit, dict) and limit.get("why"):
            entry["limit"] = limit
            shown = self.limit_shown(limit)
            if shown:
                self.limit = {**limit, "shown_by": shown}
                logger.info("Limit shown by %s: %s", shown, limit["why"])
            else:
                entry["limit_refused"] = "measured_by names no measured stage of this run"
                logger.info("Limit refused (%s): %s", entry["limit_refused"], limit["why"])
        self.rounds.append(entry)
        if self.limit:  # shown: no stage left can gain, so none is scheduled
            return []
        logger.info(
            "Plateau questions: %s",
            f"next stages {[s.value for s in new_queue]}" if entry["changed"] else "no change",
        )
        return new_queue

    def limit_shown(self, limit: dict) -> str | None:
        """The measured stage of this run that a claimed limit names, or None."""
        named = limit.get("measured_by")
        named = [str(i) for i in (named if isinstance(named, list) else [named]) if i]
        for h in self.history:
            if h["measured"] and h["id"] in named:
                return h["id"]
        return None

    @property
    def notes(self) -> str:
        """The latest answers, for the prompt of the stages that follow."""
        if not self.rounds:
            return ""
        lines = []
        for a in self.rounds[-1]["answers"]:
            if isinstance(a, dict) and a.get("answer"):
                by = a.get("measured_by") or "not measured: a guess"
                lines.append(f"- {a['answer']} (measured by: {by})")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _default_filtered(stages_needed: dict[OptimizationStage, list[str]]) -> list[OptimizationStage]:
    """Default order filtered to only stages that have detected issues."""
    return [s for s in DEFAULT_STAGE_ORDER if s in stages_needed]


def _format_available(stages_needed: dict[OptimizationStage, list[str]]) -> str:
    return json.dumps({s.value: issues for s, issues in stages_needed.items()}, indent=2)


def _format_issue_summary(analysis: KernelAnalysis) -> str:
    lines = []
    for iss in analysis.detected_issues:
        proposal = ""
        if iss.issue_type == IssueType.OPEN_ENDED and iss.open_ended_proposal:
            proposal = f" | proposal: {iss.open_ended_proposal[:100]}"
        lines.append(
            f"  [{iss.severity}/5] {iss.issue_type.value}: {iss.description[:80]}{proposal}"
        )
    return "\n".join(lines) if lines else "No issues"


def _format_kernel_context(
    analysis: KernelAnalysis,
    input_shapes: list | None,
    flop: float | None,
) -> str:
    parts = [f"kernel: {analysis.kernel_name}"]
    if input_shapes:
        parts.append(f"input_shapes: {input_shapes}")
    if flop:
        parts.append(f"flop: {flop:.2e}")
    parts.append(f"uses_tensor_descriptors: {analysis.uses_tensor_descriptors}")
    parts.append(f"is_persistent: {analysis.is_persistent}")
    parts.append(f"has_fusion_opportunity: {analysis.has_fusion_opportunity}")
    parts.append(f"has_algorithmic_opportunity: {analysis.has_algorithmic_opportunity}")
    return ", ".join(parts)


def _parse_and_validate(
    raw_ordered: list,
    stages_needed: dict[OptimizationStage, list[str]],
    fallback: list[OptimizationStage],
) -> list[OptimizationStage]:
    """
    Parse the LLM output, validate each stage name, enforce hard dependencies,
    and fill in any missing needed stages at the end.
    """
    # Build stage value → enum map for fast lookup
    valid = {s.value: s for s in OptimizationStage}

    parsed: list[OptimizationStage] = []
    seen: set[OptimizationStage] = set()

    for item in raw_ordered or []:
        s_str = str(item).strip().lower()
        stage = valid.get(s_str)
        if stage is None:
            logger.debug("Planner returned unknown stage %r — skipping", s_str)
            continue
        if stage == OptimizationStage.ANALYSIS:
            continue
        if stage not in stages_needed:
            logger.debug("Planner returned stage %r with no issues — skipping", s_str)
            continue
        if stage in seen:
            continue
        parsed.append(stage)
        seen.add(stage)

    # Any needed stage the LLM omitted gets appended in default order
    for s in fallback:
        if s not in seen:
            logger.debug("Planner omitted needed stage %r — appending at end", s.value)
            parsed.append(s)
            seen.add(s)

    # Enforce hard dependency constraints via topological correction
    parsed = _enforce_dependencies(parsed)

    if not parsed:
        logger.warning("Planner produced empty stage list — using fallback")
        return fallback

    return parsed


def _enforce_dependencies(stages: list[OptimizationStage]) -> list[OptimizationStage]:
    """
    Enforce _HARD_DEPENDENCIES by moving stages that violate ordering constraints.
    """
    stages = list(stages)

    for before, after in _HARD_DEPENDENCIES:
        if before not in stages or after not in stages:
            continue
        i_before = stages.index(before)
        i_after = stages.index(after)
        if i_before > i_after:
            stages.remove(before)
            i_after = stages.index(after)
            stages.insert(i_after, before)
            logger.debug("Dependency fix: moved %s before %s", before.value, after.value)

    return stages
