"""Needs a GPU, the ``copilot`` CLI signed in, and X_FORGE_COPILOT_INTEGRATION=1: runs the
MCP ``optimize_kernel`` tool with the copilot engine on an example and checks that the result
is a measured, correct speedup with a patch."""

import os
import shutil
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not (os.environ.get("X_FORGE_COPILOT_INTEGRATION") and shutil.which("copilot")),
    reason="set X_FORGE_COPILOT_INTEGRATION=1 on a GPU host with the copilot CLI signed in",
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "gemm" / "14_Gemm_Divide_Sum_Scaling"


def test_mcp_optimize_kernel_with_copilot(tmp_path, monkeypatch):
    from x_forge import mcp_server as m

    monkeypatch.setattr(m, "JOBS", m.Jobs(tmp_path / "jobs"))
    started = m.optimize_kernel(
        str(EXAMPLE.with_suffix(".py")), name="gemm14", engine="copilot",
        spec=str(EXAMPLE.with_suffix(".yaml")), reference=str(EXAMPLE.with_suffix(".py")),
        workspace=str(tmp_path / "ws"), max_turns=40, max_trials=3,
    )  # fmt: skip
    deadline = time.time() + 3600
    while time.time() < deadline:
        status = m.job_status(started["job_id"])
        if status["state"] != "running":
            break
        time.sleep(10)
    assert status["state"] == "succeeded", status["log_tail"]
    result = status["result"]
    assert result["success"] and result["speedup"] >= 1.0
    assert result["patch"] and (tmp_path / "ws" / "usage.json").is_file()
