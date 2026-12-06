import os
import sys
import time

import pytest

from x_forge import mcp_server as m
from x_forge.procs import alive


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
    while time.time() < end and alive(pid):
        time.sleep(0.1)
    return not alive(pid)


def test_cancel_reaches_children_in_their_own_sessions(tmp_path):
    jobs = m.Jobs(tmp_path)
    job = jobs.start("t", [sys.executable, "-c", DETACHED])
    end = time.time() + 10
    while time.time() < end and not job.log.read_text().strip():
        time.sleep(0.05)
    child = int(job.log.read_text().split()[0])
    assert alive(child)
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


def test_a_patch_to_another_suffix_adds_a_file_and_keeps_the_reference(tmp_path):
    src, out = tmp_path / "k.py", tmp_path / "k.cpp"
    src.write_text("a = 1\n")
    out.write_text("int a;\n")
    jobs = m.Jobs(tmp_path)
    job = jobs.start("t", [sys.executable, "-c", "pass"])
    _wait(jobs, job, "running")
    patch = m.kernel_result(job, src, out)["patch"]
    assert "--- /dev/null" in patch and "+++ b/k.cpp" in patch and "k.py" not in patch


def test_the_root_process_gets_its_cleanup_grace(tmp_path):
    import subprocess

    from x_forge.procs import kill_tree

    done = tmp_path / "done"
    code = (f"import signal,time,pathlib\n"
            f"signal.signal(signal.SIGTERM, lambda *a: (time.sleep(0.3), pathlib.Path({str(done)!r}).touch(), exit()))\n"
            f"print('r', flush=True)\ntime.sleep(30)")  # fmt: skip
    proc = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, start_new_session=True
    )
    proc.stdout.readline()
    kill_tree(proc.pid, grace=3)
    proc.wait()
    assert done.exists()


def test_run_short_returns_json_data():
    got = m.run_short([sys.executable, "-c", "print('x {\"a\": 1}')"])
    assert got["ok"] and got["data"] == {"a": 1}
    assert not m.run_short([sys.executable, "-c", "raise SystemExit(2)"])["ok"]


from x_forge.engines.claude_engine import ClaudeEngine  # noqa: E402


class _Session:
    """What ``ClaudeEngine._run_session`` needs of an engine."""

    def _child_env(self):
        return None

    _kill = staticmethod(ClaudeEngine._kill)


def _session(tmp_path, code, deadline):
    with open(tmp_path / "log", "w") as log:
        return ClaudeEngine._run_session(
            _Session(), [sys.executable, "-c", code], tmp_path, log, deadline
        )


def test_a_session_timeout_kills_workers_in_their_own_sessions(tmp_path):
    pidfile = tmp_path / "pid"
    code = DETACHED.replace(
        "print(c.pid,flush=True)", f"open({str(pidfile)!r},'w').write(str(c.pid))"
    )
    _, timed_out = _session(tmp_path, code, time.monotonic() + 2)
    assert timed_out and _gone(int(pidfile.read_text()))


def test_an_interrupted_session_stops_its_agent(tmp_path, monkeypatch):
    pidfile = tmp_path / "pid"
    code = DETACHED.replace(
        "print(c.pid,flush=True)", f"open({str(pidfile)!r},'w').write(str(c.pid))"
    )
    real = m.subprocess.Popen

    class Interrupting(real):
        def wait(self, *a, **k):
            if not hasattr(self, "xf_seen"):
                self.xf_seen = True
                end = time.time() + 10
                while time.time() < end and not pidfile.exists():
                    time.sleep(0.05)
                raise KeyboardInterrupt
            return super().wait(*a, **k)

    import subprocess

    monkeypatch.setattr(subprocess, "Popen", Interrupting)
    try:
        _session(tmp_path, code, time.monotonic() + 600)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("the interrupt was swallowed")
    assert _gone(int(pidfile.read_text()))


def test_a_sigterm_to_xforge_stops_the_agent(tmp_path, monkeypatch):
    import signal as sg

    pidfile = tmp_path / "pid"
    code = DETACHED.replace(
        "print(c.pid,flush=True)", f"open({str(pidfile)!r},'w').write(str(c.pid))"
    )
    real = m.subprocess.Popen

    class Terminated(real):
        def wait(self, *a, **k):
            if not hasattr(self, "xf_seen"):
                self.xf_seen = True
                end = time.time() + 10
                while time.time() < end and not pidfile.exists():
                    time.sleep(0.05)
                os.kill(os.getpid(), sg.SIGTERM)
                time.sleep(5)
            return super().wait(*a, **k)

    import subprocess

    monkeypatch.setattr(subprocess, "Popen", Terminated)
    before = sg.getsignal(sg.SIGTERM)
    with pytest.raises(SystemExit):
        _session(tmp_path, code, time.monotonic() + 600)
    assert _gone(int(pidfile.read_text())) and sg.getsignal(sg.SIGTERM) is before


def test_stopping_the_server_cancels_running_jobs(tmp_path):
    jobs = m.Jobs(tmp_path)
    job = jobs.start("t", [sys.executable, "-c", DETACHED])
    end = time.time() + 10
    while time.time() < end and not job.log.read_text().strip():
        time.sleep(0.05)
    child = int(job.log.read_text().split()[0])
    jobs.stop_all()
    assert job.state == "cancelled" and _gone(child)


def test_kernel_result_ignores_agent_text_and_a_stale_file(tmp_path):
    src, out = tmp_path / "k.py", tmp_path / "k_opt.py"
    src.write_text("a = 1\n")
    out.write_text("a = 2\n")
    os.utime(out, (1, 1))  # left by an earlier run
    jobs = m.Jobs(tmp_path)
    code = "print('the agent says Total Speedup: 9.99x'); print('Total Speedup: 1.20x')"
    job = jobs.start("t", [sys.executable, "-c", code])
    _wait(jobs, job, "running")
    got = m.kernel_result(job, src, out)
    assert got["speedup"] == 1.2 and "optimized_file" not in got


def test_stopping_a_remote_job_stops_the_remote_tree(tmp_path, monkeypatch):
    stopped = []
    monkeypatch.setenv("X_FORGE_MCP_REMOTE", "ssh gpu-box")
    monkeypatch.setattr(m, "_kill_tree", lambda pid, grace=5.0: stopped.append(("local", pid)))
    monkeypatch.setattr(m.subprocess, "run", lambda cmd, **kw: stopped.append(("remote", cmd)))
    pidfile = tmp_path / "pid"
    pidfile.write_text("4242\n")
    proc = type("P", (), {"pid": 7})()
    m._stop(proc, pidfile, grace=3)
    assert stopped[0][0] == "remote" and stopped[0][1][:2] == ["ssh", "gpu-box"]
    assert "x_forge.procs 4242 3" in stopped[0][1][2]
    assert stopped[1] == ("local", 7)
    cmd = m._wrap([*m.SKILL, "validate", "k.py"], "/work", pidfile)
    assert f"echo $$ > {pidfile}" in cmd[2] and "exec x-forge-skill validate k.py" in cmd[2]


def test_a_session_under_nohup_keeps_hup_ignored(tmp_path):
    """An ignored SIGHUP (nohup) stays ignored: closing the terminal does not end the run."""
    import signal as sg

    before = sg.signal(sg.SIGHUP, sg.SIG_IGN)
    try:
        code = "import os, signal; os.kill(os.getppid(), signal.SIGHUP); print('ok')"
        assert _session(tmp_path, code, time.monotonic() + 60)[0] == 0
        assert sg.getsignal(sg.SIGHUP) is sg.SIG_IGN
    finally:
        sg.signal(sg.SIGHUP, before)


def test_copilot_takes_mains_session_arguments_without_codex_agents(tmp_path, monkeypatch):
    """The callers pass helper agents and a tool profile; copilot gets neither as flags."""
    from x_forge import agent_cli

    copilot = agent_cli.get("copilot")
    monkeypatch.setattr(type(copilot), "path", lambda self: "copilot")
    agents = ["-c", 'agents.tool-runner.config_file="x.toml"']
    start = copilot.start("p", 3, None, agents, {"read": True})
    resume = copilot.resume("s1", "p", 3, None, agents, {"read": True})
    assert "-c" not in start and "-c" not in resume and "--resume=s1" in resume
    assert copilot.agent_args(tmp_path) == []
    assert copilot.session_agents(tmp_path, ["---\nname: x\n---\nhi"]) == []
    assert not (tmp_path / ".codex").exists()
    assert copilot.interactive("k", tmp_path).startswith("copilot")
