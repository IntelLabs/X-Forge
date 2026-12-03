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
