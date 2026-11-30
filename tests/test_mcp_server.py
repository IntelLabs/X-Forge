import sys
import time

from x_forge import mcp_server as m


def _wait(jobs, job, state, seconds=10):
    end = time.time() + seconds
    while time.time() < end and jobs.get(job.id).state == state:
        time.sleep(0.05)


def test_flags_skip_unset_and_stand_alone_when_true():
    assert m._args(dsl="sycl", spec=None, auto_launch=True, no_x=False, max_turns=3) == [
        "--dsl", "sycl", "--auto-launch", "--max-turns", "3"]  # fmt: skip


def test_list_flags_become_repeated_values():
    assert m._args(only=["a", "b"], top=1) == ["--only", "a", "b", "--top", "1"]


def test_remote_prefix_runs_the_command_there(monkeypatch):
    monkeypatch.setenv("X_FORGE_MCP_REMOTE", "ssh gpu-box")
    cmd = m._wrap([*m.SKILL, "validate", "my kernel.py"], "/work")
    assert cmd[:2] == ["ssh", "gpu-box"] and len(cmd) == 3
    assert cmd[2] == "cd /work && x-forge-skill validate 'my kernel.py'"


def test_a_job_finishes_with_its_result_and_log(tmp_path):
    jobs = m.Jobs(tmp_path)
    job = jobs.start("t", [sys.executable, "-c", "print('hello')"], on_done=lambda j: {"n": 1})
    _wait(jobs, job, "running")
    got = jobs.describe(job)
    assert got["state"] == "succeeded" and "hello" in got["log_tail"]
    time.sleep(0.2)
    assert jobs.describe(job)["result"] == {"n": 1}


def test_a_failed_job_is_failed(tmp_path):
    jobs = m.Jobs(tmp_path)
    job = jobs.start("t", [sys.executable, "-c", "raise SystemExit(3)"])
    _wait(jobs, job, "running")
    assert (jobs.get(job.id).state, jobs.get(job.id).exit_code) == ("failed", 3)


def test_cancel_stops_the_whole_process_group(tmp_path):
    jobs = m.Jobs(tmp_path)
    code = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']); time.sleep(60)"  # fmt: skip
    job = jobs.start("t", [sys.executable, "-c", code])
    assert jobs.cancel(job.id) == "cancelled"
    _wait(jobs, job, "cancelled", 1)
    assert jobs.get(job.id).state == "cancelled"
    assert jobs.cancel("nope") == "unknown"


def test_kernel_result_reports_speedup_and_a_patch(tmp_path):
    src, out = tmp_path / "k.py", tmp_path / "k_opt.py"
    src.write_text("a = 1\n")
    out.write_text("a = 2\n")
    jobs = m.Jobs(tmp_path)
    job = jobs.start("t", [sys.executable, "-c", "print('Total Speedup: 1.75x')"])
    _wait(jobs, job, "running")
    got = m.kernel_result(job, src, out)
    assert got["success"] and got["speedup"] == 1.75
    assert "-a = 1" in got["patch"] and "+a = 2" in got["patch"]


def test_run_short_returns_json_data():
    got = m.run_short([sys.executable, "-c", "print('x {\"a\": 1}')"])
    assert got["ok"] and got["data"] == {"a": 1}
    assert not m.run_short([sys.executable, "-c", "raise SystemExit(2)"])["ok"]
