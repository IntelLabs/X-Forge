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


def test_nargs_flags_take_all_values_and_append_flags_repeat():
    assert m._args(only=["a", "b"], top=1) == ["--only", "a", "b", "--top", "1"]
    assert m._args(input_image=["l.png", "r.png"]) == [
        "--input-image", "l.png", "--input-image", "r.png"]  # fmt: skip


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
    assert got["result"] == {"n": 1}  # never terminal without its result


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


DETACHED = (
    "import subprocess,sys,time;"
    "c=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True);"
    "print(c.pid,flush=True);time.sleep(60)"
)  # a child in a session of its own, as the agents and benchmark workers are


def _gone(pid, seconds=10):
    end = time.time() + seconds
    while time.time() < end and m._alive(pid):
        time.sleep(0.1)
    return not m._alive(pid)


def test_cancel_reaches_children_in_their_own_sessions(tmp_path):
    jobs = m.Jobs(tmp_path)
    job = jobs.start("t", [sys.executable, "-c", DETACHED])
    end = time.time() + 10
    while time.time() < end and not job.log.read_text().strip():
        time.sleep(0.05)
    child = int(job.log.read_text().split()[0])
    assert m._alive(child)
    jobs.cancel(job.id)
    assert _gone(child)


def test_a_timeout_kills_workers_in_their_own_sessions(tmp_path):
    pidfile = tmp_path / "pid"
    code = DETACHED.replace(
        "print(c.pid,flush=True)", f"open({str(pidfile)!r},'w').write(str(c.pid))"
    )
    got = m.run_short([sys.executable, "-c", code], timeout=2)
    assert not got["ok"] and "timed out" in got["output"]
    assert _gone(int(pidfile.read_text()))


def test_benchmark_speedup_is_the_final_performance_line(monkeypatch):
    out = "Weighted: speedup=1.30x\nPerformance: baseline_us=1.0, kernel_us=1.0, speedup=none\n"
    monkeypatch.setattr(m, "run_short", lambda cmd: {"output": out})
    assert m.benchmark_kernel("a.py", "b.py")["speedup"] is None
    out = "Performance: baseline_us=2.0, kernel_us=1.0, speedup=2.00x\n"
    assert m.benchmark_kernel("a.py", "b.py")["speedup"] == 2.0


def test_the_optimized_file_takes_the_dsl_suffix(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(m, "JOBS", m.Jobs(tmp_path))
    monkeypatch.setattr(m.JOBS, "start", lambda kind, cmd, **kw: seen.update(cmd=cmd) or m.Job(
        "x", kind, cmd, tmp_path / "x.log"))  # fmt: skip
    (tmp_path / "k.py").write_text("")
    m.optimize_kernel(
        str(tmp_path / "k.py"), dsl="sycl", engine="dspy", workspace=str(tmp_path / "new")
    )
    out = seen["cmd"][seen["cmd"].index("--output") + 1]
    assert out.endswith("kernel_optimized.cpp") and (tmp_path / "new").is_dir()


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
