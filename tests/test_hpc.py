"""HPC kernels: the knowledge base, compiled sources in `validate`, and the unattended
agent sessions (rate limits, forced submits, stopping conditions) the RAJAPerf runs need."""

import argparse
from pathlib import Path

import pytest

KB = Path(__file__).resolve().parents[1] / "knowledge_base"


@pytest.mark.parametrize("dsl,device", [("cpp", "cpu"), ("sycl", "xpu"), ("triton", "xpu"),
                                        ("fortran", "cpu"), ("omp-offload", "xpu")])  # fmt: skip
def test_the_hpc_knowledge_loads_with_every_stage_known(dsl, device):
    from x_forge.knowledge.loader import _collect_yaml_files, load_knowledge_base
    from x_forge.models import OptimizationStage

    kb = load_knowledge_base(KB, dsl=dsl, device_type=device)
    hpc_files = {"kernel_methodology.yaml", "data_layout_simd.yaml", "hpc_kernel_classes.yaml",
                 "simd_isa.yaml", "fortran_patterns.yaml", "omp_offload_patterns.yaml",
                 "hpc_patterns.yaml", "hpc_loop_kernel_recipes.yaml"}  # fmt: skip
    assert not [s for s in kb.skipped if s["file"] in hpc_files]
    names = {p.name for p in _collect_yaml_files(KB, dsl, device)}
    assert {"kernel_methodology.yaml", "data_layout_simd.yaml"} <= names
    assert ("simd_isa.yaml" in names) == (device == "cpu")
    assert kb.get_by_stage(OptimizationStage.MEMORY_ACCESS)


def test_a_host_workspace_points_at_the_common_knowledge(tmp_path):
    from x_forge.claude.generator import generate_workspace
    from x_forge.config import Config

    config = Config()
    config.device_config.dsl, config.device_config.device = "cpp", "cpu"
    generate_workspace(tmp_path / "ws", config, "k", "", reference_code="x = 1\n")
    assert "`knowledge_base/common/` before choosing" in (tmp_path / "ws" / "CLAUDE.md").read_text()


def test_validate_leaves_compiled_sources_to_the_build(tmp_path, capsys):
    from x_forge.skills import validate

    trial = tmp_path / "t1" / "src" / "apps"
    trial.mkdir(parents=True)
    (trial / "K-OMP.cpp").write_text("#pragma omp parallel for\nint main() {}\n")
    with pytest.raises(SystemExit) as done:
        validate.run(argparse.Namespace(kernel_file=str(tmp_path / "t1"), dsl="cpp", stage=None,
                                        external_validate=None))  # fmt: skip
    assert done.value.code == 0
    assert "the build and the benchmark check it" in capsys.readouterr().out


def test_the_agent_waits_out_rate_limits_and_asks_unforced_where_forcing_is_refused(monkeypatch):
    import dspy

    from x_forge.agents import engineer

    seen = []

    def inner(history, **kwargs):
        seen.append(dict(kwargs.get("config") or {}))
        if len(seen) == 1:
            raise RuntimeError("Rate limit of 78000 per 60s exceeded. Please wait 2 seconds")
        if "tool_choice" in seen[-1]:
            raise RuntimeError('tool_choice: type "tool" and "any" are not supported')
        return "ok"

    slept = []
    monkeypatch.setattr(engineer.time, "sleep", slept.append)
    wrapped = engineer._CompactHistory(inner)
    config = {"tool_choice": {"type": "function"}, "reasoning_effort": None}
    assert wrapped(history=dspy.History(messages=[]), config=config) == "ok"
    assert slept == [3] and seen[-1] == {"reasoning_effort": None}
    with pytest.raises(RuntimeError, match="boom"):
        engineer._CompactHistory(lambda **k: (_ for _ in ()).throw(RuntimeError("boom")))(
            history=dspy.History(messages=[])
        )


def test_an_empty_completion_is_asked_again_a_few_times(monkeypatch):
    import dspy

    from x_forge.agents import engineer

    calls = []

    def inner(history, **kwargs):
        calls.append(kwargs.get("turn_budget"))
        if len(calls) < 3:
            raise RuntimeError("The LM returned an empty or null response.")
        return "ok"

    slept = []
    monkeypatch.setattr(engineer.time, "sleep", slept.append)
    history = dspy.History(messages=[])
    assert engineer._CompactHistory(inner)(history=history, turn_budget="Turn 3.") == "ok"
    assert slept == [5, 10]
    # the same request tends to get the same empty reply: the retry carries a reminder once
    assert calls == [
        "Turn 3.",
        f"Turn 3. {engineer.EMPTY_NUDGE}",
        f"Turn 3. {engineer.EMPTY_NUDGE}",
    ]

    def never(history, **kwargs):
        raise RuntimeError("The LM returned an empty or null response.")

    with pytest.raises(RuntimeError, match="empty"):
        engineer._CompactHistory(never)(history=dspy.History(messages=[]))
    assert len(slept) == 2 + engineer.EMPTY_RESPONSE_ATTEMPTS


def test_a_content_filter_shrinks_the_history_before_asking_again(monkeypatch):
    import dspy

    from x_forge.agents import engineer

    seen = []

    def inner(history, **kwargs):
        seen.append(len(history.messages))
        if len(seen) < 4:
            raise RuntimeError("The LM returned an empty or null response.")
        return "ok"

    monkeypatch.setattr(engineer.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        engineer, "_last_response", lambda: ("finish=content_filter", "content_filter")
    )
    wrapped = engineer._CompactHistory(inner)
    history = dspy.History(messages=[{"next_thought": f"step {i}"} for i in range(10)])
    assert wrapped(history=history) == "ok"
    assert seen == [10, 10, 10, 4] and wrapped.filtered == 3
    assert wrapped(history=history) == "ok" and seen[-1] == 4  # later turns stay shrunk


def test_a_plan_comes_first_and_holds_tuning_trials_back(tmp_path):
    from x_forge.config import Config
    from x_forge.core.trial_manager import PLAN_ATTEMPTS, TUNING_BEFORE_PLAN, TrialManager
    from x_forge.engines.agent_engine import AgentEngine

    config = Config()
    config.trial.trials_dir, config.trial.max_trials = str(tmp_path / "trials"), 20
    mgr = TrialManager(tmp_path / "trials")
    (tmp_path / "base.py").write_text("base\n")
    mgr.init("k", str(tmp_path / "base.py"), require_plan=True)
    src = tmp_path / "t.py"
    src.write_text("trial\n")

    with pytest.raises(ValueError, match="no plan yet"):
        mgr.save_trial("k", src, tuning=True)
    assert "no plan is written" in AgentEngine(config)._unfinished(tmp_path, "k")

    mgr.add_plan_items("k", [("split", "donor once vs its 2x2x2 targets"),
                             ("lanes", "8 donors in SIMD lanes")])  # fmt: skip
    with pytest.raises(ValueError, match="--plan-item"):
        mgr.save_trial("k", src)
    with pytest.raises(ValueError, match="not in the plan"):
        mgr.save_trial("k", src, plan_item="schedule")
    for _ in range(TUNING_BEFORE_PLAN):
        mgr.save_trial("k", src, tuning=True)
    with pytest.raises(ValueError, match="split, lanes"):
        mgr.save_trial("k", src, tuning=True)

    def record(tid, speedup):
        mgr.record_result("k", tid, correctness="pass", speedup=speedup, baseline_us=10.0,
                          triton_us=10.0 / speedup, source="measured")  # fmt: skip

    def status():
        return {i["id"]: i["status"] for i in mgr.plan_status("k")}

    split = mgr.save_trial("k", src, plan_item="split")
    record(split, 2.0)
    assert [i["id"] for i in mgr.open_plan_items("k")] == ["lanes"]
    assert status() == {"split": "done", "lanes": "untried"}
    assert "lanes: 8 donors in SIMD lanes" in AgentEngine(config)._unfinished(tmp_path, "k")

    lanes = mgr.save_trial("k", src, parent=split, plan_item="lanes", strategy="omp simd lanes")
    assert status()["lanes"] == "pending"
    record(lanes, 1.9)  # slower than the trial it built on
    assert status()["lanes"] == "slower"
    reason = AgentEngine(config)._unfinished(tmp_path, "k")
    assert "slower than the trial the item started from" in reason and "intrinsics" in reason
    with pytest.raises(ValueError, match="lanes"):
        mgr.save_trial("k", src, tuning=True)
    # A revision built on the slower trial is judged against where the item started (split).
    record(mgr.save_trial("k", src, parent=lanes, plan_item="lanes"), 1.95)
    assert status()["lanes"] == "slower"
    broken = mgr.save_trial("k", src, parent=lanes, plan_item="lanes")
    mgr.record_result("k", broken, correctness="fail", source="measured")
    assert status()["lanes"] == "slower"  # a failed build is not a third attempt
    record(mgr.save_trial("k", src, parent=split, plan_item="lanes"), 2.1)  # AVX-512 revision
    assert status()["lanes"] == "done"

    mgr.add_plan_items("k", [("nt", "streaming stores"), ("pf", "prefetch")])
    for _ in range(PLAN_ATTEMPTS):
        record(mgr.save_trial("k", src, parent=split, plan_item="nt"), 1.5)
    assert status()["nt"] == "ruled_out"
    pf = mgr.save_trial("k", src, parent=split, plan_item="pf")
    mgr.record_result("k", pf, correctness="fail", source="measured")
    assert status()["pf"] == "failing"
    assert "Every measured trial of pf failed" in AgentEngine(config)._unfinished(tmp_path, "k")
    record(mgr.save_trial("k", src, parent=split, plan_item="pf"), 2.2)
    mgr.save_trial("k", src, tuning=True)  # no open item: tuning is open again


def test_a_session_is_unfinished_until_max_trials_or_a_plateau(tmp_path):
    from x_forge.core.trial_manager import TrialManager

    mgr = TrialManager(tmp_path)
    (tmp_path / "base.py").write_text("base\n")
    mgr.init("k", str(tmp_path / "base.py"))
    for i, speedup in enumerate([1.5, 1.2, 1.1]):
        (tmp_path / f"t{i}.py").write_text(f"trial {i}\n")
        tid = mgr.save_trial("k", str(tmp_path / f"t{i}.py"))
        mgr.record_result("k", tid, correctness="pass", speedup=speedup, baseline_us=10.0,
                          triton_us=10.0 / speedup, source="measured")  # fmt: skip
    assert mgr.progress("k") == (3, 2)


def test_a_plateau_of_one_branch_does_not_end_the_search(tmp_path):
    from x_forge.config import Config
    from x_forge.core.trial_manager import TrialManager
    from x_forge.engines.agent_engine import AgentEngine

    config = Config()
    config.trial.trials_dir, config.trial.max_trials = str(tmp_path / "trials"), 20
    mgr = TrialManager(tmp_path / "trials")
    (tmp_path / "base.py").write_text("base\n")
    mgr.init("k", str(tmp_path / "base.py"))

    def trial(i, speedup, parent):
        (tmp_path / f"t{i}.py").write_text(f"trial {i}\n")
        tid = mgr.save_trial("k", str(tmp_path / f"t{i}.py"), parent=parent)
        mgr.record_result("k", tid, correctness="pass", speedup=speedup, baseline_us=10.0,
                          triton_us=10.0 / speedup, source="measured")  # fmt: skip

    trial(0, 2.0, None)
    trial(1, 1.5, "t0")  # schedule, NT stores, schedule: all on the best trial's branch
    trial(2, 1.4, "t1")
    trial(3, 1.3, "t0")
    assert mgr.stale_off_best_branch("k") == 0
    reason = AgentEngine(config)._unfinished(tmp_path, "k")
    assert reason and "one branch" in reason
    trial(4, 1.2, None)  # a different approach that also lost
    assert mgr.stale_off_best_branch("k") == 1
    assert AgentEngine(config)._unfinished(tmp_path, "k") is None


def test_a_halting_verdict_or_a_resume_without_a_trial_ends_the_session(tmp_path):
    import io

    from x_forge.config import Config
    from x_forge.core.trial_manager import TrialManager
    from x_forge.engines.agent_engine import AgentEngine, _ToolTrace

    config = Config()
    config.trial.trials_dir = str(tmp_path / "trials")
    mgr = TrialManager(tmp_path / "trials")
    (tmp_path / "base.py").write_text("base\n")
    mgr.init("k", str(tmp_path / "base.py"))

    trace = _ToolTrace(io.StringIO())
    trace.on_tool_end("c1", "Correctness: FAILED\nVERDICT: EXTERNAL_ERROR\nError: host died\n")
    assert trace.halted == "EXTERNAL_ERROR"
    assert AgentEngine(config)._unfinished(tmp_path, "k", trace.halted) is None
    trace.on_tool_end("c2", "Correctness: PASSED\nVERDICT: INDISTINGUISHABLE\n")
    assert trace.halted is None  # a later verdict the gate could judge

    engine = AgentEngine(config)
    assert engine._unfinished(tmp_path, "k")  # nothing measured: resumed once
    assert engine._unfinished(tmp_path, "k") is None  # and that resume saved no trial
    (tmp_path / "t0.py").write_text("trial\n")
    mgr.save_trial("k", str(tmp_path / "t0.py"))
    assert engine._unfinished(tmp_path, "k")  # a new trial is progress


@pytest.mark.parametrize("dsl, device, on_host", [("triton", "xpu", False), ("cpp", "cpu", True)])
@pytest.mark.parametrize("require_plan", [False, True])
def test_the_plan_workflow_is_in_a_workspace_only_when_asked_for(tmp_path, dsl, device, on_host,
                                                                  require_plan):  # fmt: skip
    """Off by default: a plain trial loop, as for any backend. On (the HPC workflow): the plan,
    plan items and tuning, and the intrinsics rule only on a host."""
    from x_forge.claude.generator import generate_workspace
    from x_forge.config import Config
    from x_forge.models import DSL

    config = Config()
    config.device_config.dsl, config.device_config.device = DSL(dsl), device
    config.trial.require_plan = require_plan
    ws = tmp_path / "ws"
    generate_workspace(ws, config, "k", "// kernel\n", reference_code="x = 1\n")
    text = (ws / "CLAUDE.md").read_text() + (
        ws / ".claude" / "commands" / "optimize-kernel.md"
    ).read_text()
    for marker in ("--require-plan", "trial plan", "--plan-item", "--tuning"):
        assert (marker in text) is require_plan, marker
    assert ("omp simd" in text) is (require_plan and on_host)
