"""The plateau breaker of the stage loop: questions at a plateau, a challenged stop."""

from types import SimpleNamespace

import pytest

from x_forge.config import ConfigManager, OptimizationConfig
from x_forge.models import (
    DSL,
    DetectedIssue,
    IssueType,
    KernelAnalysis,
    OptimizationStage,
    StageResult,
)
from x_forge.pipeline import XForgePipeline
from x_forge.planner import PLATEAU_QUESTIONS, PlateauBreaker

S = OptimizationStage
ANALYSIS = KernelAnalysis(kernel_name="k", detected_issues=[])


class StubPlanner:
    """Answers ``rethink`` from a function of its arguments and keeps the calls."""

    def __init__(self, answer=lambda **kw: None):
        self.answer = answer
        self.calls = []

    def rethink(self, **kw):
        self.calls.append(kw)
        return self.answer(**kw)


def _result(stage, speedup=None, success=True):
    return StageResult(stage=stage, success=success, input_code="a", speedup=speedup)


def _run(breaker, stages, total):
    """Record ``stages`` as measured, each leaving the total speedup at ``total``."""
    for s in stages:
        breaker.record(s, _result(s, speedup=1.0), total)


def test_flat_stages_are_a_plateau_and_gaining_ones_are_not():
    flat = PlateauBreaker(StubPlanner(), target=2.0, plateau_stages=3)
    _run(flat, [S.ALGORITHMIC, S.DTYPE_FIX], 1.01)
    assert flat.plateaued() is None  # too few stages yet
    _run(flat, [S.FUSION], 1.01)
    assert "from 1.000x to 1.010x" in flat.plateaued()

    gaining = PlateauBreaker(StubPlanner(), target=2.0, plateau_stages=3)
    _run(gaining, [S.ALGORITHMIC, S.DTYPE_FIX, S.FUSION], 1.2)
    assert gaining.plateaued() is None

    at_target = PlateauBreaker(StubPlanner(), target=2.0, plateau_stages=2)
    _run(at_target, [S.ALGORITHMIC, S.DTYPE_FIX, S.FUSION], 2.5)
    assert at_target.plateaued() is None

    unmeasured = PlateauBreaker(StubPlanner(), target=2.0, plateau_stages=2)
    _run(unmeasured, [S.ALGORITHMIC, S.DTYPE_FIX], None)
    assert unmeasured.plateaued() is None

    off = PlateauBreaker(StubPlanner(), target=2.0, plateau_stages=2, plateau_gain=0)
    _run(off, [S.ALGORITHMIC, S.DTYPE_FIX], 1.0)
    assert off.plateaued() is None


def test_a_plateau_asks_the_questions_once_and_reorders_what_is_left():
    def answer(**kw):
        return {
            "answers": [{"question": 2, "answer": "launches", "measured_by": "1:algorithmic"}],
            "ordered_stages": ["persistent_kernel", "autotuning", "algorithmic"],
        }

    planner = StubPlanner(answer)
    breaker = PlateauBreaker(planner, target=2.0, plateau_stages=2)
    available = {S.ALGORITHMIC: ["x"], S.AUTOTUNING: ["y"], S.PERSISTENT_KERNEL: ["z"]}
    queue = [S.AUTOTUNING]

    _run(breaker, [S.ALGORITHMIC], 1.0)
    assert breaker.after_stage(queue, available, ANALYSIS) == queue and not planner.calls
    _run(breaker, [S.DTYPE_FIX], 1.0)
    got = breaker.after_stage(queue, available, ANALYSIS)

    # a stage not tried yet is added; one that was tried is not brought back at a plateau
    assert got == [S.PERSISTENT_KERNEL, S.AUTOTUNING]
    assert len(planner.calls) == 1 and planner.calls[0]["because"].startswith("a plateau")
    assert S.ALGORITHMIC not in planner.calls[0]["available"]
    assert breaker.rounds[0]["answers"][0]["answer"] == "launches"
    assert "launches (measured by: 1:algorithmic)" in breaker.notes
    # the next plateau needs as many stages again
    _run(breaker, [S.PERSISTENT_KERNEL], 1.0)
    assert breaker.after_stage(got, available, ANALYSIS) == got and len(planner.calls) == 1


def test_no_answer_at_a_plateau_leaves_the_list_as_it_was():
    breaker = PlateauBreaker(StubPlanner(), target=2.0, plateau_stages=1)
    _run(breaker, [S.ALGORITHMIC], 1.0)
    assert breaker.after_stage([S.FUSION], {S.FUSION: ["x"]}, ANALYSIS) == [S.FUSION]
    assert breaker.rounds[0]["changed"] is False and breaker.notes == ""


def test_a_stop_below_the_target_is_challenged_and_an_unshown_limit_is_refused():
    planner = StubPlanner(lambda **kw: {"limit": {"why": "the bytes", "measured_by": "a guess"}})
    breaker = PlateauBreaker(planner, target=2.0, challenges=2)
    _run(breaker, [S.ALGORITHMIC], 1.1)

    # a refused limit does not end the challenges: the stop stands once they are spent
    assert breaker.challenge({S.ALGORITHMIC: ["x"]}, ANALYSIS) == []
    assert len(planner.calls) == 2 and breaker.limit is None
    assert all(r.get("limit_refused") for r in breaker.rounds)
    # the second ask is not the first again: it sees the refusal and why
    assert planner.calls[0]["earlier"] == []
    assert planner.calls[1]["earlier"][0]["limit_refused"]
    assert breaker.challenge({S.ALGORITHMIC: ["x"]}, ANALYSIS) == [] and len(planner.calls) == 2


def test_a_challenge_may_bring_back_a_stage_that_was_tried():
    planner = StubPlanner(lambda **kw: {"ordered_stages": ["algorithmic", "fusion"]})
    breaker = PlateauBreaker(planner, target=2.0)
    _run(breaker, [S.ALGORITHMIC], 1.1)

    # fusion has no issue now, so it is not the planner's to add
    assert breaker.challenge({S.ALGORITHMIC: ["x"]}, ANALYSIS) == [S.ALGORITHMIC]
    assert breaker.challenged == 1


def test_a_limit_named_by_a_measured_stage_ends_the_run():
    planner = StubPlanner(
        lambda **kw: {"limit": {"why": "the bytes it must read", "measured_by": "1:algorithmic"}}
    )
    breaker = PlateauBreaker(planner, target=2.0)
    _run(breaker, [S.ALGORITHMIC], 1.1)

    assert breaker.challenge({S.ALGORITHMIC: ["x"]}, ANALYSIS) == []
    assert breaker.limit["shown_by"] == "1:algorithmic" and len(planner.calls) == 1


def test_a_limit_shown_at_a_plateau_schedules_no_more_stages():
    planner = StubPlanner(
        lambda **kw: {
            "ordered_stages": ["fusion"],
            "limit": {"why": "the bytes it must read", "measured_by": "1:algorithmic"},
        }
    )
    breaker = PlateauBreaker(planner, target=2.0, plateau_stages=1)
    _run(breaker, [S.ALGORITHMIC], 1.0)

    assert breaker.after_stage([S.FUSION], {S.FUSION: ["x"]}, ANALYSIS) == []
    assert breaker.limit["shown_by"] == "1:algorithmic"


def test_the_history_carries_each_stage_s_time_changes_and_error():
    breaker = PlateauBreaker(StubPlanner(), target=2.0)
    done = StageResult(
        stage=S.FUSION,
        success=True,
        input_code="a",
        metrics_after={"execution_time_ms": 4.0},
        changes_made=["fused the epilogue"],
    )
    failed = StageResult(
        stage=S.AUTOTUNING, success=False, input_code="a", error_message="did not compile"
    )
    breaker.record(S.FUSION, done, 2.5)
    breaker.record(S.AUTOTUNING, failed, 2.5)

    first, second = breaker.history
    assert first["ms"] == 4.0 and first["changes"] == ["fused the epilogue"] and first["measured"]
    assert "error" not in first and second["error"] == "did not compile"

    # the optimizers report microseconds
    timed = StageResult(
        stage=S.FUSION, success=True, input_code="a", metrics_after={"time_us": 2500.0}
    )
    breaker.record(S.FUSION, timed, 4.0)
    assert breaker.history[-1]["ms"] == 2.5 and breaker.history[-1]["measured"]


def test_a_stage_that_failed_or_was_not_timed_shows_no_limit():
    breaker = PlateauBreaker(StubPlanner(), target=2.0)
    breaker.record(S.ALGORITHMIC, _result(S.ALGORITHMIC, speedup=1.2, success=False), 1.0)
    breaker.record(S.FUSION, _result(S.FUSION), 1.0)
    assert breaker.limit_shown({"measured_by": ["1:algorithmic", "2:fusion"]}) is None


def test_no_challenge_at_the_target_or_without_a_measurement():
    planner = StubPlanner()
    reached = PlateauBreaker(planner, target=2.0)
    _run(reached, [S.ALGORITHMIC], 2.0)
    unmeasured = PlateauBreaker(planner, target=2.0)
    _run(unmeasured, [S.ALGORITHMIC], None)
    off = PlateauBreaker(planner, target=2.0, challenges=0)
    _run(off, [S.ALGORITHMIC], 1.0)

    for breaker in (reached, unmeasured, off):
        assert breaker.challenge({S.ALGORITHMIC: ["x"]}, ANALYSIS) == []
    assert not planner.calls


def test_the_planner_gets_every_question_numbered(monkeypatch):
    from x_forge.planner import PlannerAgent

    seen = {}

    def predictor(**kw):
        seen.update(kw)
        return SimpleNamespace(answers=[], ordered_stages=["fusion"], limit=None, rationale="r")

    planner = object.__new__(PlannerAgent)
    planner._rethink_predictor = predictor
    got = planner.rethink("why", [], [S.FUSION], {S.FUSION: ["x"]}, ANALYSIS)

    assert got == {"answers": [], "ordered_stages": ["fusion"], "limit": {}, "rationale": "r"}
    assert seen["questions"].count("\n") == len(PLATEAU_QUESTIONS) - 1
    assert seen["questions"].startswith("1. ") and seen["remaining_stages"] == '["fusion"]'
    assert seen["current_code"] == seen["reference_code"] == seen["profile"] == ""
    assert seen["original_ms"] == "" and seen["earlier_rounds"] == "[]"

    # the evidence the questions ask about reaches the predictor
    planner.rethink(
        "why",
        [],
        [],
        {},
        ANALYSIS,
        code="k()",
        reference_code="ref()",
        profile="hot: k",
        original_ms=10.0,
    )
    assert seen["original_ms"] == "10"
    assert (seen["current_code"], seen["reference_code"], seen["profile"]) == (
        "k()",
        "ref()",
        "hot: k",
    )

    def broken(**kw):
        raise RuntimeError("no answer")

    planner._rethink_predictor = broken
    assert planner.rethink("why", [], [], {}, ANALYSIS) is None


def test_the_template_renders():
    from x_forge.prompts import render_signature_instructions

    text = render_signature_instructions("plateau_signature")
    assert "measured_by" in text and "limit" in text


def test_thresholds_are_defaults_the_environment_overrides(monkeypatch):
    for name in ("PLATEAU_STAGES", "PLATEAU_GAIN", "PLATEAU_CHALLENGES"):
        monkeypatch.delenv(name, raising=False)
    got = ConfigManager().config.optimization
    assert (got.plateau_stages, got.plateau_gain, got.plateau_challenges) == (
        OptimizationConfig.plateau_stages,
        OptimizationConfig.plateau_gain,
        OptimizationConfig.plateau_challenges,
    )

    monkeypatch.setenv("PLATEAU_STAGES", "5")
    monkeypatch.setenv("PLATEAU_GAIN", "0.1")
    monkeypatch.setenv("PLATEAU_CHALLENGES", "0")
    got = ConfigManager().config.optimization
    assert (got.plateau_stages, got.plateau_gain, got.plateau_challenges) == (5, 0.1, 0)


# ── the stage loop of the pipeline ──────────────────────────────────────────


def _issue(issue_type):
    return DetectedIssue(issue_type=issue_type, severity=3, description="d", suggested_fix="f")


class LoopPlanner(StubPlanner):
    def plan(self, stages_needed, **kw):
        return list(stages_needed)


class LoopOptimizer:
    """Each stage changes the code and reports the speedup it is given."""

    def __init__(self, speedup):
        self.speedup = speedup
        self.ran = []
        self.notes = []

    def optimize_stage(self, code, stage, perf_context, **kw):
        self.ran.append(stage)
        self.notes.append(perf_context["plateau_notes"])
        return StageResult(
            stage=stage,
            success=True,
            input_code=code,
            output_code=code + f"# {len(self.ran)}\n",
            speedup=self.speedup,
        )


@pytest.fixture
def loop(monkeypatch):
    """A pipeline whose stage loop runs on stubs, the original timed at 10 ms."""
    from x_forge.knowledge.patterns import get_stage_for_issue

    issues = [i for i in IssueType if get_stage_for_issue(i) in (S.ALGORITHMIC, S.FUSION)]
    by_stage = {get_stage_for_issue(i): i for i in issues}
    issues = [_issue(by_stage[S.ALGORITHMIC]), _issue(by_stage[S.FUSION])]

    class Analyzer:
        def analyze(self, *a, **kw):
            return KernelAnalysis(kernel_name="k", detected_issues=issues)

    class Executor:
        def execute(self, *a, **kw):
            return SimpleNamespace(success=True, tflops=1.0, execution_time_ms=10.0)

    monkeypatch.setattr("x_forge.core.executor.KernelBenchExecutor", Executor)
    monkeypatch.setattr("x_forge.pipeline.get_device_config_for_pipeline", lambda **kw: {})

    def make(planner, speedup, **optimization):
        pipeline = object.__new__(XForgePipeline)
        pipeline.config = SimpleNamespace(
            optimization=SimpleNamespace(
                **{
                    "target_dtype": None,
                    "target_speedup": 2.0,
                    "plateau_stages": 3,
                    "plateau_gain": 0.02,
                    "plateau_challenges": 2,
                    **optimization,
                }
            ),
            device_config=SimpleNamespace(device="xpu", dsl=DSL.TRITON),
            logging=SimpleNamespace(save_intermediate=False),
        )
        pipeline.executor = Executor()
        pipeline.trial_manager = None
        pipeline.profiler = None
        pipeline.optimizer = LoopOptimizer(speedup)
        pipeline.analyzer = Analyzer()
        pipeline.planner = planner
        pipeline.coordinator = None
        pipeline._save_results = lambda result: None
        pipeline._resolve_tolerances = lambda *a, **kw: (1e-3, 1e-3)
        return pipeline

    return make


def _optimize(pipeline):
    return pipeline.optimize(
        kernel_code="def kernel():\n    return 1\n",
        reference_code="",
        kernel_name="k",
        input_shapes=[(2, 2)],
    )


def test_the_loop_stops_at_the_end_of_the_plan_once_the_target_is_reached(loop):
    planner = LoopPlanner()
    pipeline = loop(planner, speedup=3.0)
    result = _optimize(pipeline)

    assert pipeline.optimizer.ran == [S.ALGORITHMIC, S.FUSION]
    assert not planner.calls and result.success


def test_the_loop_challenges_a_stop_below_the_target_and_runs_what_the_answers_add(loop):
    def answer(**kw):
        if len(planner.calls) > 1:
            return None
        return {
            "answers": [{"question": 4, "answer": "fuse again", "measured_by": "2:fusion"}],
            "ordered_stages": ["fusion"],
        }

    planner = LoopPlanner(answer)
    pipeline = loop(planner, speedup=1.1)
    result = _optimize(pipeline)

    # the plan, the stage the first challenge brought back, then a stop after the second
    assert pipeline.optimizer.ran == [S.ALGORITHMIC, S.FUSION, S.FUSION]
    assert len(planner.calls) == 2 and "ran out below the target" in planner.calls[0]["because"]
    assert pipeline.optimizer.notes == ["", "", "- fuse again (measured by: 2:fusion)"]
    assert result.success and len(result.stages_applied) == 3


def test_the_loop_ends_at_a_shown_limit_without_a_second_challenge(loop):
    planner = LoopPlanner(
        lambda **kw: {"limit": {"why": "its bytes", "measured_by": "1:algorithmic"}}
    )
    pipeline = loop(planner, speedup=1.1)
    _optimize(pipeline)

    assert pipeline.optimizer.ran == [S.ALGORITHMIC, S.FUSION] and len(planner.calls) == 1


def test_the_loop_stops_at_a_limit_shown_at_a_plateau(loop):
    planner = LoopPlanner(
        lambda **kw: {"limit": {"why": "its bytes", "measured_by": "1:algorithmic"}}
    )
    pipeline = loop(planner, speedup=1.0, plateau_stages=1)
    _optimize(pipeline)

    # fusion was left in the plan, but the limit says no stage can gain
    assert pipeline.optimizer.ran == [S.ALGORITHMIC] and len(planner.calls) == 1
    assert planner.calls[0]["code"].startswith("def kernel()")
    assert planner.calls[0]["original_ms"] == 10.0


def test_the_loop_asks_at_a_plateau_with_stages_left(loop):
    planner = LoopPlanner(lambda **kw: {"ordered_stages": ["fusion"]})
    pipeline = loop(planner, speedup=1.0, plateau_stages=1, plateau_challenges=0)
    _optimize(pipeline)

    assert pipeline.optimizer.ran == [S.ALGORITHMIC, S.FUSION]
    assert len(planner.calls) == 1 and planner.calls[0]["because"].startswith("a plateau")
    assert planner.calls[0]["remaining"] == [S.FUSION]


def test_the_react_optimizer_gets_the_performance_context(monkeypatch):
    from x_forge.agents import react_agent

    seen = {}

    class Agent:
        def __init__(self, **kw):
            pass

        def __call__(self, **kw):
            seen.update(kw)
            raise RuntimeError("stop after the prompt")

    monkeypatch.setattr(react_agent.dspy, "ReActV2", Agent)
    agent = object.__new__(react_agent.OptimizerReActAgent)
    agent.dsl = DSL.TRITON
    agent.extra_instructions = ""
    agent.max_iterations = 1
    agent._get_stage_issues = lambda analysis, stage: [_issue(next(iter(IssueType)))]
    agent._get_stage_patterns = lambda stage: ""
    agent._create_verify_tool = lambda **kw: lambda code: ""
    monkeypatch.setattr(
        "x_forge.core.device_query.format_device_config_for_llm", lambda *a, **kw: ""
    )

    agent.optimize_stage(
        code="k()",
        stage=S.FUSION,
        analysis=ANALYSIS,
        xpu_config={},
        perf_context={"original_ms": 10.0, "plateau_notes": "- launches (measured by: 1:x)"},
    )
    assert "- launches (measured by: 1:x)" in seen["performance_context"]
