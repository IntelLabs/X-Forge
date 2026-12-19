"""Frontend unit tests: no device, no network; the agent runs against a stub ``claude``."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from xe_forge.dsl_registry import get_stages_for_dsl
from xe_forge.frontend import analyze, formula, manifest
from xe_forge.models import DSL, OptimizationStage
from xe_forge.skills.capture import _counters, _usable

# ── OpenCL ──────────────────────────────────────────────────────────────────


def test_opencl_kernel_is_a_python_file():
    # The OpenCL C source is a string in a Python file that KernelBench imports.
    assert DSL.OPENCL.kernel_ext == ".py"
    assert DSL.OPENCL.code_language == "python"


def test_opencl_has_no_triton_stages():
    stages = set(get_stages_for_dsl("opencl"))
    assert OptimizationStage.ANALYSIS in stages
    for triton_only in (
        OptimizationStage.AUTOTUNING,
        OptimizationStage.TENSOR_DESCRIPTORS,
        OptimizationStage.PERSISTENT_KERNEL,
    ):
        assert triton_only not in stages


# ── counters: unknown is not zero ───────────────────────────────────────────


def _record(kernel, time_ns, read, write, util):
    return {
        "kernel": kernel,
        "time_ns": time_ns,
        "memory": {"read": {"bytes": read}, "write": {"bytes": write}},
        "counters": {"XVE_ACTIVE_UTILIZATION[%]": util},
    }


def test_counters_keep_unknown_as_none():
    out = _counters({"records": [_record("k", 1000, None, None, None)]})
    assert out["k"] == {"gb_per_s": None, "util_pct": None, "us": 1.0}


def test_counters_average_only_measured_records():
    out = _counters(
        {"records": [_record("k", 1000, 600, 400, 80.0), _record("k", 1000, None, 5, None)]}
    )
    # Only the first record measured both; its 1000 B / 1000 ns and 80 % are not halved.
    assert out["k"]["gb_per_s"] == 1.0
    assert out["k"]["util_pct"] == 80.0
    assert out["k"]["us"] == 2.0


def test_records_without_a_time_are_no_counters():
    """What the PixArt-Sigma capture got back: records, samples, launches -- no values.

    ``capture run`` chose its success branch on ``if records:``, so it reported "counters
    for 134 records", wrote counters.json, deleted the metrics files with the scratch
    directory and left every bound on arithmetic without saying so.
    """
    empty = [
        {"kernel": "k", "time_ns": None, "samples": 196, "launches": 196, "counters": {},
         "memory": {"read": {"bytes": None}, "write": {"bytes": None}}}
    ]  # fmt: skip
    assert _usable(empty) == []  # so the no-records branch runs and says so
    assert _counters({"records": empty}) == {}  # and nothing would have survived anyway
    assert len(_usable([*empty, _record("k", 1000, 600, 400, 80.0)])) == 1


def _workload(kernels):
    return SimpleNamespace(framework_meta={"kernels": kernels}, device_us=sum(kernels.values()))


def test_sol_ignores_kernels_with_unknown_counters():
    calib = {"bandwidth_gbs": 100.0}
    w = _workload({"k": 10.0})
    unknown = {"counters": {"k": {"gb_per_s": None, "util_pct": 90.0, "us": 10.0}}}
    assert analyze._sol_parts(w, calib, unknown) is None  # unmeasured, not 0% of peak
    known = {"counters": {"k": {"gb_per_s": 95.0, "util_pct": 10.0, "us": 10.0}}}
    sol, mem, comp = analyze._sol_parts(w, calib, known)
    assert sol == pytest.approx(0.95) and mem == pytest.approx(0.95)
    assert comp == pytest.approx(0.10)


def test_sol_needs_a_bandwidth_peak():
    w = _workload({"k": 10.0})
    ctx = {"counters": {"k": {"gb_per_s": 95.0, "util_pct": 10.0, "us": 10.0}}}
    assert analyze._sol_parts(w, {}, ctx) is None


# ── names into paths ────────────────────────────────────────────────────────


def test_sidecar_keeps_a_dotted_kernel_name(tmp_path):
    a = manifest.sidecar(tmp_path / "rms_norm.fwd__bench-t1", ".status.json")
    b = manifest.sidecar(tmp_path / "rms_norm.fwd__bench-t512", ".status.json")
    assert a.name == "rms_norm.fwd__bench-t1.status.json"
    assert a != b


def test_repo_path_is_one_filename_part():
    assert "/" not in manifest._flat("vllm/csrc")
    assert manifest._flat("vllm-xpu-kernels") == "vllm-xpu-kernels"


# ── formulas from agents are bounded ────────────────────────────────────────


@pytest.mark.parametrize("expr", ["10**10**10", "2**(T*H)", "(-2)**0.5", "1/0"])
def test_formula_rejects_unbounded_or_invalid(expr):
    start = time.monotonic()
    assert formula.evaluate(expr, {"T": 4096, "H": 4096}) is None
    assert time.monotonic() - start < 1.0


def test_formula_evaluates_costs():
    assert formula.evaluate("2*M*N*K", {"M": 2, "N": 3, "K": 4}) == 48.0
    assert formula.evaluate("M//2 + 1", {"M": 7}) == 4.0


def test_formula_caps_a_read_by_a_window():
    """An attention's KV read: the context, capped by a window that is -1 for none."""
    kv = "B*(K if W < 0 else min(K, W + 1))"
    assert formula.names(kv) == {"B", "K", "W"}  # min is not a dim
    assert formula.evaluate(kv, {"B": 8, "K": 4343, "W": -1}) == 8 * 4343
    assert formula.evaluate(kv, {"B": 8, "K": 4343, "W": 255}) == 8 * 256
    assert formula.evaluate("max(A, B) - 2*B", {"A": 1, "B": 2}) is None  # a cost is >= 0
    assert formula.names("print(A)") is None and formula.names("min(*A)") is None


def _windowed(window: int, us: float):
    from xe_forge.frontend.ir import CapturedOp, TensorArg

    return CapturedOp(id=f"op-{window}", framework_op="fa::fwd", args=[TensorArg([8, 128], "bfloat16"),
                      None], scalars=[None, str(window)], kernel_symbols={"fmha": us}, calls=1,
                      device_us=us)  # fmt: skip


def test_every_runtime_size_at_a_token_count_reaches_the_spec(tmp_path):
    """Decode steps share a token count but not a context length: each is a variant of its
    own, and the inputs check reads each one's own calls and time."""
    from xe_forge.frontend import canonical, ir, manifest, naming
    from xe_forge.frontend.analyze import Entry
    from xe_forge.skills.inputs import shares

    def op(tokens, ctx, us):
        return ir.CapturedOp(id=f"op-{tokens}-{ctx}", framework_op="fa::fwd",
                             args=[ir.TensorArg([tokens, 128], "bfloat16"), None],
                             scalars=[None, str(ctx)], kernel_symbols={"fmha": us}, calls=1,
                             device_us=us,
                             framework_meta={"named": {"route": "kernel", "name": "fmha",
                                                       "family": "attention"}})  # fmt: skip

    ops = [op(512, 512, 90.0), op(4, 513, 10.0), op(4, 514, 11.0), op(4, 515, 12.0)]
    (w,) = canonical.workloads(ops, 123.0, naming.name_op)
    spec, record = manifest.build_spec(Entry(name="fmha", repo="r", dsl="sycl", workloads=[w],
                                             decisions=[], target="kernel"))  # fmt: skip
    dims = sorted((v[0]["dims"]["ARG0_D0"], v[0]["dims"]["ARG1"]) for k, v in spec.items()
                  if k.startswith("bench"))  # fmt: skip
    assert dims == [(4, 513), (4, 514), (4, 515), (512, 512)]
    cap = tmp_path / "capture.json"
    ir.dump(ir.CaptureRun(run={}, ops=ops, workloads=[w]), cap)
    got = shares({"dataset": str(cap), "variants": record})
    assert sorted(v["device_us"] for v in got.values()) == [10.0, 11.0, 12.0, 90.0]


def _row_capture(row, ops_us):
    """A capture at ``row``: prefill at batch x input tokens, decode at batch, ``ops_us`` each."""
    from xe_forge.frontend import ir

    tokens = (row["batch"] * row["input_len"], row["batch"])
    ops = [ir.CapturedOp(id=f"op{t}", framework_op="aten::gelu",
                         args=[ir.TensorArg([t, 128], "bfloat16")], kernel_symbols={"gelu": us},
                         calls=2, device_us=us) for t, us in zip(tokens, ops_us, strict=True)]  # fmt: skip
    rt = {k: row[k] for k in ("batch", "input_len", "output_len")}
    return ir.CaptureRun(run={"runtime": rt, "total_device_us": sum(ops_us),
                              "attributed_device_us": sum(ops_us)}, ops=ops)  # fmt: skip


def test_rows_merge_into_one_workload_spanning_every_rows_shapes():
    """Each row's ops scaled to its weight of the anchor's time, time per call kept: the
    same op at another row's token counts is more shapes of one workload."""
    from xe_forge.frontend import rows

    anchor = {"batch": 8, "input_len": 64, "output_len": 4, "weight": 0.75}
    other = {"batch": 1, "input_len": 64, "output_len": 4, "weight": 0.25}
    merged = rows.merge([_row_capture(anchor, [90.0, 10.0]), _row_capture(other, [30.0, 10.0])],
                        [anchor, other])  # fmt: skip
    (w,) = merged.workloads
    hist = next(iter(w.var_axes.values()))
    assert {t: h["device_us"] for t, h in hist.items()} == {"512": 67.5, "8": 7.5, "64": 18.75,
                                                             "1": 6.25}  # fmt: skip
    assert merged.run["total_device_us"] == 100.0 and w.device_us == 100.0
    op = next(o for o in merged.ops if o.id == "r02:op64")
    assert op.device_us / op.calls == 15.0  # time per call is the row's own
    assert op.framework_meta["row"] == 2 and merged.run["runtime"]["rows"][1] == other


def test_rows_merge_each_kernels_counters_by_its_scaled_time():
    from xe_forge.frontend import rows

    anchor = {"batch": 8, "input_len": 64, "output_len": 4, "weight": 0.5}
    other = {"batch": 1, "input_len": 64, "output_len": 4, "weight": 0.5}
    caps = [_row_capture(anchor, [90.0, 10.0]), _row_capture(other, [40.0, 10.0])]
    caps[0].run["counters"] = {"gelu": {"us": 100.0, "gb_per_s": 400.0, "util_pct": 10.0}}
    caps[1].run["counters"] = {"gelu": {"us": 50.0, "gb_per_s": 100.0, "util_pct": None}}
    got = rows.merge(caps, [anchor, other]).run["counters"]["gelu"]
    # the second row counts as much time as the first (weight 0.5 of 100 us each)
    assert got == {"us": 100.0, "gb_per_s": 250.0, "util_pct": 10.0}


def test_rows_file_puts_the_largest_row_first_and_refuses_a_bad_one(tmp_path):
    from xe_forge.frontend import rows

    f = tmp_path / "rows.yaml"
    f.write_text("rows:\n - {batch: 1, input_len: 4096, output_len: 8, weight: 0.2}\n"
                 " - {batch: 32, input_len: 512, output_len: 8, weight: 0.8}\n")  # fmt: skip
    assert [r["batch"] for r in rows.load(f)] == [32, 1]
    for bad in ("rows: []", "rows:\n - {batch: 1, input_len: 8, output_len: 8, weight: 0.5}",
                "rows:\n - {batch: 1, input_len: 8, weight: 1}",
                "rows:\n - {batch: 0, input_len: 8, output_len: 8, weight: 1}",
                "rows: [a: {b"):  # fmt: skip
        f.write_text(bad)
        with pytest.raises(ValueError):
            rows.load(f)


@pytest.mark.parametrize("ignore_env, kept, kept_batch", [(False, False, 1), (False, True, 1),
                                                         (False, True, 2), (True, False, 1)])  # fmt: skip
def test_other_rows_rerun_the_launcher_at_their_size_with_no_agent(
    tmp_path, monkeypatch, ignore_env, kept, kept_batch
):
    from xe_forge.frontend import cli, ir
    from xe_forge.skills.capture import _sha256

    anchor = {"batch": 8, "input_len": 64, "output_len": 4, "weight": 0.5}
    other = {"batch": 1, "input_len": 64, "output_len": 4, "weight": 0.5}
    (tmp_path / "launcher").mkdir()
    (tmp_path / "launcher" / "run.sh").write_text("#!/bin/sh\n")
    (tmp_path / "names.json").write_text("{}")
    ir.dump(_row_capture(anchor, [90.0, 10.0]), tmp_path / "capture.json")
    raw = tmp_path / "rows" / "02" / "raw"
    if kept:  # a row this launcher already captured at its size is read again, not rerun
        raw.mkdir(parents=True)
        sha = _sha256(tmp_path / "launcher" / "run.sh")
        rt = {"batch": kept_batch, "input_len": 64, "output_len": 4}
        (raw / "run.json").write_text(json.dumps({"launcher_sha256": sha, "runtime": rt}))
    calls = []

    def tool(py, *argv, problems=None, **env):
        calls.append(argv[1])
        if argv[1] == "run":
            assert env["XF_BATCH"] == "1" and env["FRAMEWORK_PYTHON"] == "/fw/python"
        else:
            assert "--names" in argv and py == "/fw/python"
            ir.dump(_row_capture(anchor if ignore_env else other, [30.0, 10.0]), argv[4])
        return 0

    monkeypatch.setattr(cli, "_tool", tool)
    got, problem = cli.capture_rows(SimpleNamespace(rows=[anchor, other]), tmp_path, "/fw/python")
    assert calls == (["parse"] if kept and kept_batch == 1 else ["run", "parse"])
    assert (got is None) == ignore_env == ("XF_BATCH=1" in (problem or ""))
    if got is not None:
        assert len(ir.load(got).ops) == 4


@pytest.mark.parametrize("config_args, n", [(None, 1), (["ARG1"], 2), (["arg1"], 2)])
def test_config_args_make_each_value_a_workload(config_args, n):
    """A window is a scalar like a size, so only the naming agent's config_args split on it."""
    from xe_forge.frontend import canonical, naming

    ops = [_windowed(-1, 130.0), _windowed(255, 14.0)]
    for op in ops:
        op.framework_meta["named"] = {"route": "kernel", "name": "fmha", "family": "attention",
                                      **({"config_args": config_args} if config_args else {})}  # fmt: skip
    got = canonical.workloads(ops, 144.0, naming.name_op)
    assert len(got) == n
    if n == 2:
        assert sorted(w.dims["ARG1"] for w in got) == [-1, 255]


def test_naming_refuses_config_args_that_are_not_scalar_dims(tmp_path):
    from xe_forge.frontend import naming

    listing = {"op": {"args": [{"name": "q", "shape": [8, 128]}, {"name": "w", "value": "255"}],
                      "dims": {"ARG0_D0": 8, "ARG0_D1": 128, "ARG1": 255}}}  # fmt: skip
    entry = {"route": "aten", "config_args": ["ARG1"]}
    assert naming.validate({"ops": {"op": entry}}, listing, tmp_path) == []
    for bad in (["ARG0_D0"], "ARG1", ["nope"]):
        problems = naming.validate({"ops": {"op": dict(entry, config_args=bad)}}, listing, tmp_path)
        assert any("config_args" in p for p in problems), bad


# ── the agent runner, against a stub claude ─────────────────────────────────

STUB = """\
#!{python}
# First call: non-ASCII output, then error_max_turns. Resume: a detached sleeper, then the answer.
import json, os, subprocess, sys
def out(o): print(json.dumps(o, ensure_ascii=False, separators=(',', ':')))  # compact, as claude
argv = sys.argv[1:]
if "--resume" not in argv:
    out({{"type": "assistant", "text": "build \\u2014 caf\\u00e9 \\u2014 " * 200}})
    out({{"type": "result", "subtype": "error_max_turns", "session_id": "s-1"}})
    sys.exit(1)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
open("{pidfile}", "w").write(str(child.pid))
open("answer.json", "w").write(json.dumps({{"ok": True}}))
out({{"type": "result", "subtype": "success", "session_id": "s-1"}})
"""


CODEX_STUB = """\
#!{python}
# `codex exec --json`: first call stops with no answer; `exec ... resume <id>` finishes.
import json, subprocess, sys
def out(o): print(json.dumps(o, separators=(',', ':')))
argv = sys.argv[1:]
assert argv[0] == "exec" and "--json" in argv, argv
out({{"type": "thread.started", "thread_id": "t-1"}})
if "resume" not in argv:
    out({{"type": "item.completed", "item": {{"type": "agent_message", "text": "caf\\u00e9 " * 200}}}})
    out({{"type": "turn.completed", "usage": {{}}}})
    sys.exit(0)
assert argv[argv.index("resume") + 1] == "t-1", argv
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
open("{pidfile}", "w").write(str(child.pid))
open("answer.json", "w").write(json.dumps({{"ok": True}}))
out({{"type": "turn.completed", "usage": {{}}}})
"""

STUBS = {"claude": STUB, "codex": CODEX_STUB}


def _stub_cli(tmp_path, monkeypatch, backend: str, text: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / backend
    stub.write_text(text)
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("XE_FORGE_AGENT", backend)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); it is dead for our purpose.
    status = Path(f"/proc/{pid}/status")
    return not (status.is_file() and "\nState:\tZ" in status.read_text())


@pytest.mark.parametrize("backend", ["claude", "codex"])
def test_agent_resumes_after_non_ascii_and_kills_detached_work(tmp_path, monkeypatch, backend):
    from xe_forge.frontend import agent

    pidfile = tmp_path / "child.pid"
    _stub_cli(tmp_path, monkeypatch, backend,
              STUBS[backend].format(python=sys.executable, pidfile=pidfile))  # fmt: skip
    monkeypatch.setattr(agent, "RESUMES", 1)

    got = agent.run("frontend-resume.md.j2", {}, tmp_path / "work", "answer.json", "python", 5)

    assert got == {"ok": True}
    pid = int(pidfile.read_text())
    deadline = time.monotonic() + 15
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not _alive(pid), "the session's detached work outlived the step"


ONESHOT_STUB = """\
#!{python}
# Records its argv and cwd, checks the staged input, answers the way its CLI does.
import json, os, sys
argv = sys.argv[1:]
json.dump({{"argv": argv, "cwd": os.getcwd()}}, open("{record}", "w"))
assert open("inputs/config.json").read() == '{{"x": 1}}'
if {reject}:
    print('{reject_line}'); sys.exit(1)
answer = {{"rows": [{{"batch": 1}}]}}
if "{backend}" == "codex":
    open(argv[argv.index("-o") + 1], "w").write(json.dumps(answer))
    print(json.dumps({{"type": "turn.completed"}}))
else:
    print(json.dumps({{"type": "result", "structured_output": answer}}))
"""

REJECT = {"claude": '{"type":"system","subtype":"api_retry","error_status":401}',
          "codex": '{"type":"turn.failed","error":{"message":"401 Unauthorized"}}'}  # fmt: skip


@pytest.mark.parametrize("backend", ["claude", "codex"])
@pytest.mark.parametrize("reject", [False, True])
def test_oneshot_stages_inputs_and_reads_the_answer(tmp_path, monkeypatch, backend, reject):
    from xe_forge import agent_cli as agents
    from xe_forge.frontend import agent

    record = tmp_path / "argv.json"
    _stub_cli(tmp_path, monkeypatch, backend, ONESHOT_STUB.format(
        python=sys.executable, record=record, backend=backend, reject=reject,
        reject_line=REJECT[backend]))  # fmt: skip
    schema = {"type": "object", "properties": {"rows": {"type": "array"}}}
    if reject:
        with pytest.raises(agents.AgentError, match="rejected"):
            agent.oneshot("suggest rows", {"config.json": '{"x": 1}'}, schema)
        return
    assert agent.oneshot("suggest rows", {"config.json": '{"x": 1}'}, schema) == {
        "rows": [{"batch": 1}]}  # fmt: skip
    argv = json.loads(record.read_text())["argv"]
    assert argv[-1] == "suggest rows" if backend == "codex" else argv[1] == "suggest rows"


def test_tool_profiles_map_to_each_cli(tmp_path, monkeypatch):
    """Read-only is confined and shell-free on claude; on codex reads go through a
    read-only sandboxed shell with no network. Nothing beyond the profile is granted."""
    from xe_forge import agent_cli as agents

    for name in ("claude", "codex"):
        _stub_cli(tmp_path, monkeypatch, name, "#!/bin/sh\n")
    schema, answer = tmp_path / "s.json", tmp_path / "a.json"
    schema.write_text("{}")
    claude = agents.get("claude").oneshot("p", schema, answer, agents.READ_ONLY)
    assert "--restricted" in claude and "dontAsk" in claude
    assert claude[claude.index("--tools") + 1] == "Read,Glob,Grep"
    codex = agents.get("codex").oneshot("p", schema, answer, agents.READ_ONLY)
    assert codex[codex.index("--sandbox") + 1] == "read-only"
    assert "sandbox_workspace_write.network_access=false" in codex
    assert "web_search=disabled" in codex
    assert "--dangerously-bypass-approvals-and-sandbox" not in codex
    none = agents.get("claude").oneshot("p", schema, answer, {"read": False})
    assert none[none.index("--tools") + 1] == "" and "--allowedTools" not in none
    assert "features.shell_tool=false" in agents.get("codex").oneshot(
        "p", schema, answer, {"read": False})  # fmt: skip
    with pytest.raises(agents.AgentError, match="unknown agent CLI"):
        agents.get("gemini")


def test_codex_reads_the_generated_workspace(tmp_path):
    from xe_forge import agent_cli as agents

    (tmp_path / ".claude" / "agents").mkdir(parents=True)
    (tmp_path / ".claude" / "commands").mkdir()
    (tmp_path / "CLAUDE.md").write_text("# Workflow\n")
    (tmp_path / ".claude" / "commands" / "optimize-kernel.md").write_text("Optimize `$ARGUMENTS`.")
    (tmp_path / ".claude" / "agents" / "tool-runner.md").write_text(
        '---\nname: tool-runner\ndescription: "Run tools"\ntools: Bash\n---\nRun "it".\n'
    )
    codex = agents.get("codex")
    codex.prepare(tmp_path)
    text = (tmp_path / "AGENTS.md").read_text()
    assert text.endswith("# Workflow\n") and ".claude/agents/<name>.md` (tool-runner)" in text
    toml = (tmp_path / ".codex" / "agents" / "tool-runner.toml").read_text()
    assert 'name = "tool-runner"' in toml and 'developer_instructions = "Run \\"it\\"."' in toml
    assert codex.task(tmp_path, "rmsnorm") == "Optimize `rmsnorm`."
    assert agents.get("claude").task(tmp_path, "rmsnorm") == "/optimize-kernel rmsnorm"
    assert agents.get("codex").auth_failed(REJECT["codex"])
    assert agents.get("claude").auth_failed(REJECT["claude"])
    assert not agents.get("claude").auth_failed('{"type":"assistant","text":"401"}')


def test_optimize_records_the_repo_revision(tmp_path):
    from xe_forge.frontend.cli import _git_revision

    repo = tmp_path / "kernels"
    repo.mkdir()

    def git(*a):
        return subprocess.run(
            ["git", "-C", str(repo), *a], check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    git("remote", "add", "origin", "https://example.invalid/kernels.git")
    (repo / "k.cl").write_text("// v1\n")
    git("add", "k.cl")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "v1")

    rev = _git_revision(repo)
    assert rev["commit"] == git("rev-parse", "HEAD")
    assert rev["url"] == "https://example.invalid/kernels.git"
    assert rev["dirty"] is False
    (repo / "k.cl").write_text("// v2\n")
    assert _git_revision(repo)["dirty"] is True
    assert _git_revision(tmp_path / "missing")["commit"] is None


def test_optimize_session_finds_this_interpreter_first():
    from xe_forge.frontend.cli import _session_env

    first = _session_env()["PATH"].split(os.pathsep)[0]
    assert first == str(Path(sys.executable).parent)


# ── capture tools: the instruments and checks around an agent's launcher ────

UNITRACE_STUB = """#!/bin/bash
# Stub unitrace: run the launcher, then write a device-timing table where -o pointed.
while [[ $1 == -* ]]; do [[ $1 == -o ]] && { out=$2; shift; }; [[ $1 == --group ]] && shift; shift; done
"$@" || exit $?
cat > "${out%.txt}.123.txt" <<'T'
== Device timing ==
Kernel, Calls, Time (ns), Time (%), Average (ns), Min (ns), Max (ns)
"rms_opt_123_0_0__sa[SIMD16 {1; 1; 1} {16; 1; 1}]", 4, 8000, 40, 2000, 2000, 2000
"gemm_kernel", 2, 12000, 60, 6000, 6000, 6000
T
# --chrome-kernel-logging: one gpu_op per launch, into the working directory.
r='rms_opt_123_0_0__sa[SIMD16 {1; 1; 1} {16; 1; 1}]'
ev() { printf '{"ph": "X", "cat": "gpu_op", "name": "%s", "ts": %s, "dur": %s},' "$1" "$2" "$3"; }
{ printf '{"traceEvents": ['; ev gemm_kernel 1 6.0; ev "$r" 10 2.0; ev "$r" 20 2.0
  ev gemm_kernel 30 6.0; ev "$r" 40 2.0; ev "$r" 50 2.0
  printf '{"ph": "M", "name": "process_name"}]}'; } > python.123.json
"""

LAUNCHER = """#!/bin/bash
cat > "$RAW_DIR/meta.json" <<'J'
{"framework": "toyfw", "framework_version": "1", "model": {"name": "toy"},
 "runtime": {"batch": 1, "precision": "float16", "quantization": "float16"}, "device": {"type": "xpu"}}
J
cat > "$RAW_DIR/ops.json" <<'J'
{"rms": {"framework_op": "toy::RMS", "kernels": ["^rms_opt"], "calls": 4,
         "args": [{"name": "x", "shape": [4, 896], "dtype": "float16"}]},
 "fc": {"framework_op": "toy::FC", "kernels": ["^gemm_kernel$"%s],
        "args": [{"name": "x", "shape": [4, 896], "dtype": "float16"}]}}
J
"""


def _tool(*argv):
    r = subprocess.run([sys.executable, "-m", "xe_forge.skills", *argv], capture_output=True,
                       text=True, env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)))  # fmt: skip
    return r.returncode, r.stdout + r.stderr


def _exe(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_capture_tools_on_an_agent_op_map(tmp_path):
    unitrace = _exe(tmp_path / "unitrace", UNITRACE_STUB)
    launcher = _exe(tmp_path / "run.sh", LAUNCHER % "")
    raw = tmp_path / "raw"
    code, out = _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace", str(unitrace))
    assert code == 0, out
    assert json.loads((raw / "unitrace_kernels.json").read_text())["rms_opt_123_0_0__sa"] == {
        "us": 8.0, "calls": 4}  # fmt: skip
    code, out = _tool("capture", "parse", str(raw), "-o", str(tmp_path / "capture.json"))
    assert code == 0, out
    cap = json.loads((tmp_path / "capture.json").read_text())
    assert cap["run"]["attributed_pct"] == 100.0
    assert cap["run"]["launcher_sha256"]
    assert {o["framework_op"]: o["device_us"] for o in cap["ops"]} == {"toy::FC": 12.0,
                                                                       "toy::RMS": 8.0}  # fmt: skip


# Two identical runs of the workload, and a stray launch before them -- the lazy allocation
# or one-off init every real launcher makes. The timeline is then an odd length, which is all
# the old check tested for.
UNITRACE_STUB_STRAY = UNITRACE_STUB.replace(
    "{ printf '{\"traceEvents\": ['; ev gemm_kernel 1 6.0;",
    "{ printf '{\"traceEvents\": ['; ev one_off_init 0 1.0; ev gemm_kernel 1 6.0;",
)

# A launcher that ran the workload twice, honours XE_FORGE_TRACE_STEPS, and reports which
# pass it is in: $RAW_DIR differs between the two, so each pass leaves its own note.
LAUNCHER_TWICE = """#!/bin/bash
echo "${XE_FORGE_TRACE_STEPS:-unset}" > "$RAW_DIR/steps_seen"
# Beside the launcher, so it survives the instrumented pass's scratch being removed: one
# line per pass, in order, which is the only way to see what the second pass was given.
echo "${XE_FORGE_TRACE_STEPS:-unset}" >> "$(dirname "$0")/steps_log"
cat > "$RAW_DIR/meta.json" <<J
{"framework": "toyfw", "framework_version": "1", "model": {"name": "toy"},
 "runtime": {"batch": 1, "precision": "float16", "quantization": "float16", "steps": ${XE_FORGE_TRACE_STEPS:-50}},
 "device": {"type": "xpu"}, "repeats": 2}
J
cat > "$RAW_DIR/ops.json" <<'J'
{"rms": {"framework_op": "toy::RMS", "kernels": ["^rms_opt"], "calls": 2,
         "args": [{"name": "x", "shape": [4, 896], "dtype": "float16"}]},
 "fc": {"framework_op": "toy::FC", "kernels": ["^gemm_kernel$"],
        "args": [{"name": "x", "shape": [4, 896], "dtype": "float16"}]}}
J
"""


def test_capture_parse_takes_two_identical_runs_with_a_stray_launch(tmp_path):
    """The window is checked by the work in it, not by the timeline's length being even."""
    unitrace = _exe(tmp_path / "unitrace", UNITRACE_STUB_STRAY)
    launcher = _exe(tmp_path / "run.sh", LAUNCHER_TWICE)
    raw = tmp_path / "raw"
    code, out = _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace", str(unitrace))
    assert code == 0, out
    t = json.loads((raw / "unitrace_launches.json").read_text())
    assert t["total"] % t["repeats"], "the point of this test is an odd timeline"
    assert t["match"] == 1.0 and t["stray"] == 1
    code, out = _tool("capture", "parse", str(raw), "-o", str(tmp_path / "capture.json"))
    assert code == 0, out


def test_capture_parse_refuses_a_window_that_is_not_the_run_before_it(tmp_path):
    """A launcher whose two runs differ is still caught: only the second one was warm."""
    half = UNITRACE_STUB.replace('ev gemm_kernel 30 6.0; ev "$r" 40 2.0; ev "$r" 50 2.0',
                                 "ev other_kernel 30 6.0; ev other_kernel 40 2.0")  # fmt: skip
    unitrace = _exe(tmp_path / "unitrace", half)
    launcher = _exe(tmp_path / "run.sh", LAUNCHER_TWICE)
    raw = tmp_path / "raw"
    assert (
        _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace", str(unitrace))[0] == 0
    )
    code, out = _tool("capture", "parse", str(raw), "-o", str(tmp_path / "capture.json"))
    assert code == 1
    assert "not the work the run before it did" in out


def test_capture_run_shortens_only_the_instrumented_pass(tmp_path):
    """--trace-steps reaches the unitrace pass and never the timed one."""
    unitrace = _exe(tmp_path / "unitrace", UNITRACE_STUB_STRAY)
    launcher = _exe(tmp_path / "run.sh", LAUNCHER_TWICE)
    raw = tmp_path / "raw"
    code, out = _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace",
                      str(unitrace), "--trace-steps", "2")  # fmt: skip
    assert code == 0, out
    # The timed pass writes $RAW_DIR itself; the instrumented one writes the scratch copy,
    # which `capture run` removes -- so the note that survives is the timed pass's.
    assert (raw / "steps_seen").read_text().strip() == "unset"
    assert (tmp_path / "steps_log").read_text().split() == ["unset", "2"]
    # And the capture describes the timed pass: 50 steps, whatever the other one ran.
    assert json.loads((raw / "run.json").read_text())["runtime"]["steps"] == 50
    assert json.loads((raw / "run.json").read_text())["trace_steps"] == 2
    _, out = _tool("capture", "parse", str(raw), "-o", str(tmp_path / "capture.json"))
    assert "over 2 step(s)" in out, out


@pytest.mark.parametrize("exported", [None, "2"])
def test_capture_run_trace_steps_zero_measures_the_whole_workload_twice(tmp_path, monkeypatch,
                                                                        exported):  # fmt: skip
    """0 is the whole workload under unitrace too, and it holds against an exported value."""
    if exported:
        monkeypatch.setenv("XE_FORGE_TRACE_STEPS", exported)
    unitrace = _exe(tmp_path / "unitrace", UNITRACE_STUB_STRAY)
    launcher = _exe(tmp_path / "run.sh", LAUNCHER_TWICE)
    raw = tmp_path / "raw"
    code, out = _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace",
                      str(unitrace), "--trace-steps", "0")  # fmt: skip
    assert code == 0, out
    assert (tmp_path / "steps_log").read_text().split() == ["unset", "unset"]
    assert json.loads((raw / "run.json").read_text())["trace_steps"] is None


def test_capture_run_says_when_the_launcher_ignores_trace_steps(tmp_path):
    """A launcher written before the variable keeps working, and is not claimed to be short."""
    unitrace = _exe(tmp_path / "unitrace", UNITRACE_STUB)
    launcher = _exe(tmp_path / "run.sh", LAUNCHER % "")  # never reads the variable
    raw = tmp_path / "raw"
    code, out = _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace",
                      str(unitrace), "--trace-steps", "2")  # fmt: skip
    assert code == 0, out
    assert "does not read XE_FORGE_TRACE_STEPS" in out
    assert json.loads((raw / "run.json").read_text())["trace_steps"] is None
    _, out = _tool("capture", "parse", str(raw), "-o", str(tmp_path / "capture.json"))
    assert "step(s)" not in out, out


def test_capture_run_keeps_an_exported_trace_steps_out_of_the_timed_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("XE_FORGE_TRACE_STEPS", "2")
    unitrace = _exe(tmp_path / "unitrace", UNITRACE_STUB_STRAY)
    launcher = _exe(tmp_path / "run.sh", LAUNCHER_TWICE)
    raw = tmp_path / "raw"
    assert (
        _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace", str(unitrace))[0] == 0
    )
    assert (raw / "steps_seen").read_text().strip() == "unset"


def test_capture_parse_refuses_invented_or_double_claimed_kernels(tmp_path):
    unitrace = _exe(tmp_path / "unitrace", UNITRACE_STUB)
    launcher = _exe(tmp_path / "run.sh", LAUNCHER % ', "^rms_opt", "^no_such_kernel"')
    raw = tmp_path / "raw"
    assert (
        _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace", str(unitrace))[0] == 0
    )
    code, out = _tool("capture", "parse", str(raw), "-o", str(tmp_path / "capture.json"))
    assert code == 1
    assert "matches no kernel unitrace saw" in out and "claimed by both" in out


def test_capture_parse_refuses_a_tampered_raw(tmp_path):
    unitrace = _exe(tmp_path / "unitrace", UNITRACE_STUB)
    launcher = _exe(tmp_path / "run.sh", LAUNCHER % "")
    raw = tmp_path / "raw"
    assert (
        _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace", str(unitrace))[0] == 0
    )
    (raw / "unitrace_kernels.json").write_text("{}")
    code, out = _tool("capture", "parse", str(raw), "-o", str(tmp_path / "capture.json"))
    assert code == 1 and "changed since" in out


def test_bound_tool_lists_workloads_by_share(tmp_path):
    unitrace = _exe(tmp_path / "unitrace", UNITRACE_STUB)
    launcher = _exe(tmp_path / "run.sh", LAUNCHER % "")
    raw, cap = tmp_path / "raw", tmp_path / "capture.json"
    assert (
        _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace", str(unitrace))[0] == 0
    )
    assert _tool("capture", "parse", str(raw), "-o", str(cap))[0] == 0
    code, out = _tool("bound", str(cap), "--json", "--min-share", "0")
    assert code == 0, out
    rows = json.loads(out)
    assert [r["op"] for r in rows] == ["toy::FC", "toy::RMS"]  # costliest first
    assert rows[0]["share"] == 0.6 and rows[0]["eff"] is None  # no calibration, no counters
    # A draft names.json is applied first: what the naming agent's answer makes of the capture.
    names = tmp_path / "names.json"
    names.write_text(json.dumps({"ops": {"toy::RMS": {"route": "kernel", "name": "rms_v2"}}}))
    code, out = _tool("bound", str(cap), "--json", "--min-share", "0", "--names", str(names))
    rows, _, problem = out.partition("bound: PROBLEM")  # the run's weights check on the draft
    assert code == 0 and "rms_v2" in [r["kernel"] for r in json.loads(rows)], out
    # Its FC carries no weight argument, and nothing else in the capture does either, so the
    # declaration cannot be supported. The message says that rather than naming GEMMs: a
    # capture can legitimately have none, and one that did was refused for it.
    assert "no weight was captured at all" in problem
    # With the namer's ops.json, the draft is validated as the run will: what it drops is shown.
    listing = tmp_path / "ops.json"
    listing.write_text(json.dumps({"toy::RMS": {"args": [], "dims": {}}}))
    code, out = _tool("bound", str(cap), "--json", "--min-share", "0", "--names", str(names),
                      "--ops", str(listing), "--repos", str(tmp_path))  # fmt: skip
    assert code == 0 and "bound: INVALID 'toy::RMS': repo None" in out, out
    assert "rms_v2" not in out.partition("bound:")[0]  # applied as the run keeps it: unnamed


def test_a_cost_over_unknown_dims_loses_the_cost_not_the_naming(tmp_path):
    """A GEMM named right with a cost over M/N/K (not dims of the op) keeps its gemm."""
    from xe_forge.frontend import naming

    (tmp_path / "repo").mkdir()
    listing = {"op": {"args": [{"name": "x", "shape": [4, 8]}, {"name": "w", "shape": [16, 8]}],
                      "dims": {"X_D0": 4, "X_D1": 8, "W_D0": 16, "W_D1": 8}}}  # fmt: skip
    entry = {"route": "kernel", "name": "k", "repo": "repo", "dsl": "sycl",
             "gemm": {"activation": "x", "weight": "w", "n_axis": 0},
             "cost": {"bytes": "M*K", "flops": "2*M*N*K"},
             "kernels": {"a": {"route": "aten", "cost": {"bytes": "X_D0*X_D1"}},
                         "b": {"route": "aten", "cost": {"bytes": "N"}}}}  # fmt: skip
    got, problems = naming.keep_valid({"ops": {"op": entry}, "model": {}}, listing, tmp_path)
    e = got["ops"]["op"]
    assert e["gemm"] and "cost" not in e and "cost" not in e["kernels"]["b"]
    assert e["kernels"]["a"]["cost"] == {"bytes": "X_D0*X_D1"}  # a valid one is kept
    assert len(problems) == 3 and all("that cost dropped" in p for p in problems)
    bad = dict(entry, route="nowhere")  # any other problem still drops the entry
    got, _ = naming.keep_valid({"ops": {"op": bad}, "model": {}}, listing, tmp_path)
    assert got["ops"] == {}


def test_a_bad_config_arg_loses_the_config_args_not_the_attentions_kv_args(tmp_path):
    """vLLM 403197: config_args by an unknown name dropped the attention op, kv_args and all."""
    from xe_forge.frontend import naming

    (tmp_path / "repo").mkdir()
    listing = {"op": {"args": [{"name": "arg0", "shape": [8, 128]},
                               {"name": "arg1", "shape": [64, 4, 128]},
                               {"name": "arg19", "value": "-1"}],
                      "dims": {"ARG0_D0": 8, "ARG0_D1": 128, "ARG1_D0": 64, "ARG1_D1": 4,
                               "ARG1_D2": 128, "ARG19": -1}}}  # fmt: skip
    entry = {"route": "kernel", "name": "fmha", "repo": "repo", "dsl": "sycl",
             "kv_args": ["arg1"], "config_args": ["arg19"]}  # fmt: skip
    # An argument's name is accepted as its dim's (ARG19), as kv_args and token_arg name them.
    assert naming.validate({"ops": {"op": entry}}, listing, tmp_path) == []
    got, problems = naming.keep_valid(
        {"ops": {"op": dict(entry, config_args=["window"])}, "model": {}}, listing, tmp_path
    )
    assert got["ops"]["op"]["kv_args"] == ["arg1"] and "config_args" not in got["ops"]["op"]
    assert len(problems) == 1 and problems[0].endswith("that config_args dropped")
    for field, bad in (("kv_args", [["arg1"]]), ("token_arg", ["arg0"])):  # not a crash
        got, _ = naming.keep_valid({"ops": {"op": dict(entry, **{field: bad})}, "model": {}},
                                   listing, tmp_path)  # fmt: skip
        assert field not in got["ops"]["op"] and got["ops"]["op"]["name"] == "fmha"


def test_naming_family_is_free_text_and_a_bad_gemm_spec_degrades(tmp_path):
    from xe_forge.frontend import canonical, naming
    from xe_forge.frontend.ir import CapturedOp, TensorArg

    (tmp_path / "repo").mkdir()
    listing = {"op": {"args": [{"name": "x", "shape": [4, 8]}, {"name": "w", "shape": [16, 8]}],
                      "dims": {}}}  # fmt: skip
    entry = {"route": "kernel", "name": "k", "repo": "repo", "dsl": "sycl", "family": "ssm_scan",
             "gemm": {"activation": "x", "weight": "w", "n_axis": "zero", "grouped": "yes"}}  # fmt: skip
    assert naming.validate({"ops": {"op": entry}}, listing, tmp_path) == []
    bad = dict(entry, family="Not A Word")
    assert any(
        "lowercase word" in p for p in naming.validate({"ops": {"op": bad}}, listing, tmp_path)
    )
    op = CapturedOp(id="op-0", framework_op="op", args=[TensorArg([4, 8], "float16"),
                    TensorArg([16, 8], "float16")], framework_meta={"arg_names": ["x", "w"]})  # fmt: skip
    got = canonical._one_gemm(op, entry["gemm"])  # malformed n_axis/grouped: no N, no crash
    assert got == {"M": 4, "K": 8, "grouped": False}


SPLIT_LAUNCHER = """#!/bin/bash
cat > "$RAW_DIR/meta.json" <<'J'
{"framework": "toyfw", "model": {"name": "toy"}, "runtime": {"batch": 1, "precision": "float16", "quantization": "float16"}, "device": {}}
J
cat > "$RAW_DIR/ops.json" <<'J'
{"rms": {"framework_op": "toy::RMS", "kernels": ["^rms_opt"]},
 "fc_q": {"framework_op": "toy::FC", "kernels": ["^gemm_kernel$"], "launches": [[0, 1]],
          "args": [{"name": "x", "shape": [4, 896], "dtype": "float16"}]},
 "fc_o": {"framework_op": "toy::FC", "kernels": ["^gemm_kernel$"], "launches": [%s],
          "args": [{"name": "x", "shape": [4, 128], "dtype": "float16"}]}}
J
"""


def test_timeline_follows_submission_not_skewed_start_times(tmp_path):
    from xe_forge.skills.capture import _timeline

    def ev(name, ts, i=None):
        return {"ph": "X", "cat": "gpu_op", "name": name, "ts": ts, "dur": 1.0,
                **({"args": {"id": str(i)}} if i is not None else {})}  # fmt: skip

    # a oneDNN gemm reported as starting before the kernel submitted just ahead of it
    (tmp_path / "python.1.json").write_text(json.dumps({"traceEvents": [
        ev("norm", 0.0, 1), ev("convert", 20.5, 2), ev("gemm_kernel", 4.3, 3)]}))  # fmt: skip
    (tmp_path / "python.2.json").write_text(json.dumps({"traceEvents": [
        ev("later", 300.0), ev("first_of_2", 100.0)]}))  # fmt: skip
    assert [n for n, _ in _timeline(tmp_path)] == [
        "norm", "convert", "gemm_kernel", "first_of_2", "later"]  # fmt: skip


@pytest.mark.parametrize("w0, w1, bad", [
    (["in0", "weight"], ["in0", "weight"], False),
    (["in0", "const:layers.0.w"], ["in0", "const:layers.1.w"], True),
    (["in0", "weight"], ["in0", "weight", "bias"], False),  # another arity: another signature
])  # fmt: skip
def test_ops_json_nodes_of_one_type_name_their_arguments_by_role(w0, w1, bad):
    from xe_forge.skills.capture import _ops_summary

    def fc(names):
        return {
            "framework_op": "FC",
            "kernels": ["^gemm$"],
            "args": [{"name": n, "shape": [16, 8], "dtype": "float16"} for n in names],
        }

    ops = {"fc0": fc(w0), "fc1": fc(w1), "fc2": fc(w1)}
    _, problems = _ops_summary(ops, [["gemm", 1.0, 1]], False)
    hits = [p for p in problems if "name their arguments differently" in p]
    assert len(hits) == bad, problems  # one per type, not one per node


@pytest.mark.parametrize(
    "fc_o, problem",
    [("[3, 4]", None), ("[0, 1]", "claimed by both"), ("[1, 2]", "matches none of its kernel")],
)
def test_capture_parse_splits_a_shared_kernel_by_launch(tmp_path, fc_o, problem):
    unitrace = _exe(tmp_path / "unitrace", UNITRACE_STUB)
    launcher = _exe(tmp_path / "run.sh", SPLIT_LAUNCHER % fc_o)
    raw, cap = tmp_path / "raw", tmp_path / "capture.json"
    code, out = _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace", str(unitrace))
    assert code == 0, out
    assert len(json.loads((raw / "unitrace_launches.json").read_text())["launches"]) == 6
    code, out = _tool("capture", "parse", str(raw), "-o", str(cap))
    if problem:
        assert code == 1 and problem in out, out
        return
    assert code == 0, out
    ops = json.loads(cap.read_text())["ops"]
    fcs = sorted((o["args"][0]["shape"][1], o["device_us"], o["calls"]) for o in ops
                 if o["framework_op"] == "toy::FC")  # fmt: skip
    assert fcs == [(128, 6.0, 1), (896, 6.0, 1)]  # one gemm_kernel launch each


def test_counters_bound_only_a_kernel_of_one_workload_that_they_sampled():
    calib = {"bandwidth_gbs": 100.0}
    w1, w2 = _workload({"gemm_kernel": 10.0}), _workload({"gemm_kernel": 10.0})
    w1.workload_id, w2.workload_id = "gemm/a", "gemm/b"
    good = {"gb_per_s": 50.0, "util_pct": 10.0, "us": 20.0}
    # One library kernel for two matmuls: its averaged counters bound neither.
    ctx = {"counters": {"gemm_kernel": good}, "shared": {"gemm_kernel"}}
    assert analyze._sol_parts(w1, calib, ctx) is None
    # Its own kernel, but sampled for 2 of its 10 us: a few launches, not the kernel.
    ctx = {"counters": {"gemm_kernel": dict(good, us=2.0)}, "shared": set()}
    assert analyze._sol_parts(w1, calib, ctx) is None
    ctx = {"counters": {"gemm_kernel": good}, "shared": set()}
    assert analyze._sol_parts(w1, calib, ctx)[0] == pytest.approx(0.5)


# ── a framework patch: the agent writes it, `patch check` and `run` gate it ─


def _ref_stub(path, bf16, fp32=None, argv=None):
    """The GPU reference: per-token gaps for the rows asked, bf16's or float32's (None: the
    float32 pass fails; a row of lists: its gaps per draw); each call's argv appended to
    ``argv``."""
    table = json.dumps({"bfloat16": [list(g) for g in bf16],
                        "float32": [list(g) for g in fp32] if fp32 else None})  # fmt: skip
    helper = path.with_suffix(".py")
    helper.write_text(f"""import json, sys
table = json.loads({table!r})
dtype, rows = sys.argv[9], sys.argv[10]
dtype = dtype if dtype == "float32" else "bfloat16"  # the first pass, any precision
if {str(argv)!r} != "None":
    open({str(argv)!r}, "a").write(json.dumps(sys.argv[1:]) + "\\n")
if table[dtype] is None:
    sys.exit("float32 does not load")
rows = [int(i) for i in rows.split(",")] if rows else range(len(table[dtype]))
runs = lambda g: g if g and isinstance(g[0], list) else [g]
print(json.dumps({{"gaps": {{str(i): runs(table[dtype][i]) for i in rows}}, "device": "cpu",
                  "transformers": ["5", "t"]}}))
""")
    return _exe(path, f'#!/bin/bash\nshift\nexec {sys.executable} {helper} "$@"\n')


def _patch_dir(tmp_path, tokens, base_from="parent", gaps=((0, 0, 0, 0), (0, 0.2, 0, 0))):
    """A clone with base + one patch commit, generate.sh emitting ``tokens``, and stubs for the
    framework interpreter (its sys.prefix) and the GPU reference (fixed per-token gaps)."""
    repos = tmp_path / "repos"
    repo = repos / "fw"
    repo.mkdir(parents=True)

    def git(*a):
        return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                               *a], check=True, capture_output=True, text=True).stdout.strip()  # fmt: skip

    git("init", "-q")
    (repo / "model.py").write_text("ARCHS = []\n")
    git("add", "."), git("commit", "-q", "-m", "base")
    base = git("rev-parse", "HEAD")
    (repo / "model.py").write_text("ARCHS = ['Toy']\n")
    git("commit", "-q", "-am", "add Toy")
    work = tmp_path / "work"
    work.mkdir()
    (work / "patch.json").write_text(json.dumps({
        "python": sys.executable, "repo": "fw", "package": "json",
        "base": base if base_from == "parent" else "0" * 40}))  # fmt: skip
    (work / "generate.sh").write_text(f"echo '{json.dumps(tokens)}' > \"$OUT/tokens.json\"\n")
    (work / "PR.md").write_text("Add the Toy architecture.\n")
    fw = _exe(tmp_path / "fw-python", "#!/bin/bash\necho /no/such/prefix\n")
    return work, repos, fw, _ref_stub(tmp_path / "ref-python", gaps)


def _check(work, repos, fw, ref):
    return _tool("patch", "check", str(work), "--repos", str(repos), "--framework-python",
                 str(fw), "--reference-python", str(ref), "--model", "toy", "--batch", "2",
                 "--input-len", "4", "--min-match", "4")  # fmt: skip


def test_patch_check_passes_a_patch_that_generates_the_reference(tmp_path):
    work, repos, fw, ref = _patch_dir(tmp_path, [[1, 2, 3, 4], [5, 6, 7, 8]])
    code, out = _check(work, repos, fw, ref)
    assert code == 0, out
    rec = json.loads((work / "check.json").read_text())
    assert rec["pass"] and rec["worst"] == [0, 0.2] and rec["files"] == ["model.py"]
    assert "ARCHS = ['Toy']" in (work / "fw.patch").read_text()  # git's diff, written by the tool
    assert "Subject: [PATCH] add Toy" in (work / "fw.mbox").read_text()  # the commit, as sent
    pr = (work / "PR.md").read_text()
    assert (
        pr.startswith("Add the Toy architecture.")
        and "| worst gap per sequence (nat) | [0, 0.2] |" in pr
    )
    _check(work, repos, fw, ref)
    assert (work / "PR.md").read_text() == pr  # a re-check replaces its numbers, never adds more


@pytest.mark.parametrize("spoil, problem", [
    (lambda work, repo: (work / "PR.md").unlink(), "no PR.md"),
    (lambda work, repo: (repo / "model.py").write_text("ARCHS = ['Toy', 'Uncommitted']\n"),
     "uncommitted changes"),
    (lambda work, repo: subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
         "--amend", "-m", "add Toy\n\nSigned-off-by: someone <s@s>"], check=True),
     "Signed-off-by"),
])  # fmt: skip
def test_patch_check_fails_a_patch_not_ready_for_its_maintainers(tmp_path, spoil, problem):
    work, repos, fw, ref = _patch_dir(tmp_path, [[1, 2, 3, 4], [5, 6, 7, 8]])
    spoil(work, repos / "fw")
    code, out = _check(work, repos, fw, ref)
    assert code == 1 and problem in out, out


def test_patch_check_uses_the_agents_reference_interpreter(tmp_path):
    """patch.json's "reference_python" (the agent's environment) runs the fixed scoring."""
    work, repos, fw, ref = _patch_dir(tmp_path, [[1, 2, 3, 4], [5, 6, 7, 8]])
    meta = json.loads((work / "patch.json").read_text())
    (work / "patch.json").write_text(json.dumps({**meta, "reference_python": str(ref)}))
    code, out = _check(work, repos, fw, tmp_path / "no-such-python")
    assert code == 0, out


@pytest.mark.parametrize("tokens, base, gaps, problem", [
    ([[1, 2, 3, 4], [5, 6, 9, 9]], "parent", [[0, 0, 0, 0], [0, 0, 4.1, 0]], "nat below"),
    ([[1, 2, 3, 4], [5, 6]], "parent", [[0, 0, 0, 0], [0, 0]], "nat below"),  # too short
    ([[1, 2, 3, 4], [5, 6, 7, 8]], "unknown", [[0] * 4] * 2, "not an ancestor"),
])  # fmt: skip
def test_patch_check_fails_a_wrong_patch(tmp_path, tokens, base, gaps, problem):
    work, repos, fw, ref = _patch_dir(tmp_path, tokens, base, gaps)
    code, out = _check(work, repos, fw, ref)
    assert code == 1 and problem in out, out


@pytest.mark.parametrize("fp32, code, worst, judge", [
    ([[0] * 4, [0, 0, 0.0, 0]], 0, [0, 0.0], ["bfloat16", "float32"]),  # bf16 wrong there: fp32 decides
    ([[0] * 4, [0, 0, 1.2, 0]], 1, [0, 1.2], ["bfloat16", "float32"]),  # fp32 agrees: still a FAIL
    ([[0] * 4, [0.5, 0, 0, 0]], 1, [0, 0.5], ["bfloat16", "float32"]),  # fp32 judges every position
    (None, 1, [0, 1.4375], ["bfloat16", "bfloat16"]),  # the float32 pass fails: bf16's verdict stands
])  # fmt: skip
def test_patch_check_judges_a_sequence_bf16_fails_again_in_float32(tmp_path, fp32, code, worst,
                                                                   judge):  # fmt: skip
    work, repos, fw, _ = _patch_dir(tmp_path, [[1, 2, 3, 4], [5, 6, 7, 8]])
    argv = tmp_path / "ref-argv"
    ref = _ref_stub(tmp_path / "ref-python", [[0] * 4, [0, 0, 1.4375, 0]], fp32, argv)
    got, out = _check(work, repos, fw, ref)
    assert got == code, out
    rec = json.loads((work / "check.json").read_text())
    assert rec["worst"] == worst and rec["judge"] == judge
    assert rec["first_gaps"][1] == [0, 0, 1.4375, 0]
    calls = [json.loads(line) for line in argv.read_text().splitlines()]
    assert [(c[8], c[9], c[10]) for c in calls] == [("bfloat16", "", "1"), ("float32", "1", "8")]


@pytest.mark.parametrize("draws, code, problem", [
    # token 2 is 0.5 off on one draw, 1.4 on another: within the reference's own spread
    ([[0] * 7 + [1.4], [0] * 7 + [0.5]], 0, ""),
    # consistent across draws: a wrong token, however noisy the rest
    ([[0] * 7 + [1.2], [0] * 7 + [1.3]], 1, "nat below"),
    # two of eight tokens pass only within the spread: too unstable to judge
    ([[0] * 6 + [1.4, 1.4], [0] * 6 + [0.5, 0.5]], 1, "too unstable"),
])  # fmt: skip
def test_patch_check_excuses_only_what_the_reference_disagrees_with_itself_on(
    tmp_path, draws, code, problem
):
    work, repos, fw, _ = _patch_dir(tmp_path, [list(range(8)), list(range(8))])
    ref = _ref_stub(tmp_path / "ref-python", [[0] * 8, [0] * 7 + [2.0]], [[0] * 8, draws])
    got, out = _tool("patch", "check", str(work), "--repos", str(repos), "--framework-python",
                     str(fw), "--reference-python", str(ref), "--model", "toy", "--batch", "2",
                     "--input-len", "4", "--min-match", "8")  # fmt: skip
    assert got == code and problem in out, out


def test_run_establishes_a_patch_then_captures_on_it(tmp_path, monkeypatch):
    from xe_forge.frontend import cli

    answers = iter([{"unsupported": "model", "what": "Toy", "reason": "registry.py:1"},
                    {"notes": "patched"}, {"launcher": "launcher/run.sh"}])  # fmt: skip
    seen = []

    def agent(step, template, ctx, cwd, answer, python, turns):
        seen.append((step, python))
        if step == "patch":
            cwd.mkdir(parents=True, exist_ok=True)
            (cwd / "patch.json").write_text('{"python": "/patched/python"}')
        return next(answers)

    monkeypatch.setattr(cli, "_agent", agent)
    checks = []
    monkeypatch.setattr(cli, "_tool", lambda py, *argv, **env: seen.append((argv[0], py))
                        or (argv[0] == "patch" and checks.append(argv)) or 0)  # fmt: skip
    a = SimpleNamespace(model="m", framework="fw", workload="text", batch=1, input_len=4,
                        output_len=2, reference_python="/ref/python")  # fmt: skip
    code, python = cli.capture(a, "/fw/python", tmp_path, 5, tmp_path / "repos")
    assert (code, python) == (0, "/patched/python")
    assert seen == [("capture", "/fw/python"), ("patch", "/fw/python"), ("patch", "/fw/python"),
                    ("capture", "/patched/python"), ("capture", "/patched/python")]  # fmt: skip
    assert json.loads((tmp_path / "stack.json").read_text())["python"] == "/patched/python"
    assert checks[0][-2:] == ("--reference-python", "/ref/python")


def test_run_stops_on_a_precision_the_device_has_no_kernel_for(tmp_path, monkeypatch):
    """A checkpoint format only emulated here is reported, never patched."""
    from xe_forge.frontend import cli

    steps = []
    monkeypatch.setattr(cli, "_agent", lambda step, *rest: steps.append(step) or
                        {"unsupported": "precision", "what": "fp4", "reason": "platform.py:1"})  # fmt: skip
    monkeypatch.setattr(cli, "_tool", lambda *a, **k: pytest.fail("nothing runs"))
    a = SimpleNamespace(
        model="m", framework="fw", workload="text", batch=1, input_len=4, output_len=2
    )
    assert cli.capture(a, "/fw/python", tmp_path, 5, tmp_path / "repos") == (3, "/fw/python")
    assert steps == ["capture"]


@pytest.mark.parametrize("refusals,recapture,code,captures", [
    (0, 0, 0, []), (1, 0, 0, [["no weight"]]), (2, 0, 1, [["no weight"]]),
    (1, 3, 3, [["no weight"]]), (1, -9, 1, [["no weight"]])])  # fmt: skip
def test_a_capture_the_named_read_refuses_goes_back_once_to_the_capture_agent(
    tmp_path, monkeypatch, refusals, recapture, code, captures
):
    from xe_forge.frontend import cli, ir

    left, seen = [refusals], []
    (tmp_path / "capture.json").write_text("{}")
    (tmp_path / "session.log").write_text("first capture")
    cap = SimpleNamespace(ops=[])
    monkeypatch.setattr(ir, "load", lambda p: cap)
    monkeypatch.setattr(cli, "_stamp", lambda c: "same")  # a fixed launcher: the same stamp

    def name(*args, **kw):
        seen.append("name")
        (tmp_path / "names.json").write_text(json.dumps({"capture": "same", "ops": {}}))

    def tool(py, *argv, problems=None, **env):
        if problems is None or not left[0]:
            return 0
        left[0] -= 1
        problems.append("no weight")
        return 1

    def capture(a, py, run_dir, turns, repos, refused=None):
        seen.append(refused)
        return recapture, "/patched/python"

    monkeypatch.setattr(cli, "name", name)
    monkeypatch.setattr(cli, "_tool", tool)
    monkeypatch.setattr(cli, "capture", capture)
    a = SimpleNamespace(name_coverage=0.99, calibration=None)
    got, python = cli.name_and_read(a, cap, tmp_path, "/fw/python", 5, tmp_path)
    assert got == code and python == ("/patched/python" if captures else "/fw/python")
    assert [s for s in seen if s != "name"] == captures
    # the new capture is named again; a failed one leaves no names.json for the next run
    assert seen.count("name") == 1 + (len(captures) if recapture == 0 else 0)
    assert (tmp_path / "names.json").is_file() == (recapture == 0)
    assert (tmp_path / "session-refused.log").is_file() == bool(captures)


def test_prompt_file_gives_each_row_its_own_slice_and_repeats_too_little_text(tmp_path):
    from xe_forge.frontend import profile

    vocab = profile.Vocab(lambda text: [ord(c) for c in text], range(10))
    f = tmp_path / "prompts.txt"
    f.write_text("abcdefgh")
    rows = profile.token_ids(vocab, 2, 4, f)
    assert rows == [[97, 98, 99, 100], [101, 102, 103, 104]] == profile.token_ids(vocab, 2, 4, f)
    assert profile.token_ids(vocab, 3, 3, f)[2] == [103, 104, 97]  # 8 ids for 3 rows of 3


def test_patch_check_scores_on_the_runs_prompt_file(tmp_path):
    work, repos, fw, ref = _patch_dir(tmp_path, [[1, 2, 3, 4], [5, 6, 7, 8]])
    argv = tmp_path / "ref-argv"
    ref = _ref_stub(tmp_path / "ref-python", [[0] * 4] * 2, argv=argv)
    code, msg = _tool("patch", "check", str(work), "--repos", str(repos), "--framework-python",
                      str(fw), "--reference-python", str(ref), "--model", "toy", "--batch", "2",
                      "--input-len", "4", "--min-match", "4", "--prompt-file", "/run/p.txt")  # fmt: skip
    assert code == 0, msg
    assert json.loads(argv.read_text())[7] == "/run/p.txt"  # the scoring's prompt file
    assert json.loads((work / "check.json").read_text())["prompt_file"] == "/run/p.txt"


@pytest.mark.parametrize("given, scored", [(None, "bfloat16"), ("float16", "float16")])
def test_patch_check_scores_first_in_the_runs_declared_precision(tmp_path, given, scored):
    work, repos, fw, ref = _patch_dir(tmp_path, [[1, 2, 3, 4], [5, 6, 7, 8]])
    argv = tmp_path / "ref-argv"
    ref = _ref_stub(tmp_path / "ref-python", [[0] * 4] * 2, argv=argv)
    code, msg = _tool("patch", "check", str(work), "--repos", str(repos), "--framework-python",
                      str(fw), "--reference-python", str(ref), "--model", "toy", "--batch", "2",
                      "--input-len", "4", "--min-match", "4",
                      *(["--precision", given] if given else []))  # fmt: skip
    assert code == 0, msg
    assert json.loads(argv.read_text())[8] == scored


@pytest.mark.parametrize("precision, passed", [("auto", None), ("float16", "float16"),
                                               ("int8", None)])  # fmt: skip
def test_run_gives_a_declared_float_precision_to_the_patch_check(
    tmp_path, monkeypatch, precision, passed
):
    from xe_forge.frontend import cli

    answers = iter([{"unsupported": "model", "what": "Toy", "reason": "r"}, {"notes": "patched"},
                    {"launcher": "launcher/run.sh"}])  # fmt: skip

    def agent(step, template, ctx, cwd, answer, python, turns):
        if step == "patch":
            cwd.mkdir(parents=True, exist_ok=True)
            (cwd / "patch.json").write_text('{"python": "/patched/python"}')
        return next(answers)

    monkeypatch.setattr(cli, "_agent", agent)
    checks = []
    monkeypatch.setattr(cli, "_tool", lambda py, *argv, **env:
                        (argv[0] == "patch" and checks.append(argv)) or 0)  # fmt: skip
    a = SimpleNamespace(model="m", framework="fw", workload="text", batch=1, input_len=4, output_len=2,
                        precision=precision)  # fmt: skip
    assert cli.capture(a, "/fw/python", tmp_path, 5, tmp_path / "repos")[0] == 0
    got = checks[0][checks[0].index("--precision") + 1] if "--precision" in checks[0] else None
    assert got == passed


def test_patch_check_gives_generate_its_natural_text_prompt_and_shape(tmp_path):
    """Without a run prompt file the check scores on its own prose, never synthetic ids, and
    tells generate.sh the prompt, shape and the tokens it will score."""
    from xe_forge.skills.patch import PROMPT

    work, repos, fw, _ = _patch_dir(tmp_path, [])
    argv = tmp_path / "ref-argv"
    ref = _ref_stub(tmp_path / "ref-python", [[0] * 4] * 2, argv=argv)
    (work / "generate.sh").write_text(  # echoes back what it was given, as its tokens
        'echo "[[$BATCH, $INPUT_LEN, $OUTPUT_LEN, 0], [0, 0, 0, 0]]" > "$OUT/tokens.json"\n'
        'echo "$PROMPT_FILE" > seen-prompt\n')  # fmt: skip
    code, msg = _check(work, repos, fw, ref)
    assert code == 0, msg
    assert json.loads((work / "check.json").read_text())["tokens"][0] == [2, 4, 4, 0]
    seen = (work / "seen-prompt").read_text().strip()
    assert seen == str(PROMPT) == json.loads(argv.read_text())[7]
    assert len(PROMPT.read_text().split()) > 800  # a 512-token row is prose, not a repeat


def test_capture_parse_refuses_inputs_that_changed_since_the_run(tmp_path):
    from xe_forge.skills.capture import _sha256

    prompts = tmp_path / "prompts.txt"
    prompts.write_text("some text")
    inputs = json.dumps({"prompts": {"file": str(prompts), "sha256": _sha256(prompts)}})
    unitrace = _exe(tmp_path / "unitrace", UNITRACE_STUB)
    launcher = _exe(tmp_path / "run.sh", (LAUNCHER % "").replace(
        '"runtime": {"batch": 1', f'"runtime": {{"batch": 1, "inputs": {inputs}'))  # fmt: skip
    raw, cap = tmp_path / "raw", tmp_path / "capture.json"
    assert (
        _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace", str(unitrace))[0] == 0
    )
    assert _tool("capture", "parse", str(raw), "-o", str(cap))[0] == 0
    prompts.write_text("other text")
    code, out = _tool("capture", "parse", str(raw), "-o", str(cap))
    assert code == 1 and "input 'prompts'" in out, out


def test_run_gives_the_prompt_file_to_the_patch_check(tmp_path, monkeypatch):
    from xe_forge.frontend import cli

    answers = iter([{"unsupported": "model", "what": "Toy", "reason": "r"}, {"notes": "patched"},
                    {"launcher": "launcher/run.sh"}])  # fmt: skip
    ctxs = []

    def agent(step, template, ctx, cwd, answer, python, turns):
        ctxs.append(ctx)
        if step == "patch":
            cwd.mkdir(parents=True, exist_ok=True)
            (cwd / "patch.json").write_text('{"python": "/patched/python"}')
        return next(answers)

    monkeypatch.setattr(cli, "_agent", agent)
    checks = []
    monkeypatch.setattr(cli, "_tool", lambda py, *argv, **env:
                        (argv[0] == "patch" and checks.append(argv)) or 0)  # fmt: skip
    inputs = {"prompts": {"file": "/run/inputs/prompts.txt", "sha256": "ab"}}
    a = SimpleNamespace(model="m", framework="fw", workload="text", batch=1, input_len=4, output_len=2,
                        inputs=inputs)  # fmt: skip
    assert cli.capture(a, "/fw/python", tmp_path, 5, tmp_path / "repos")[0] == 0
    assert all(c["inputs"] == inputs for c in ctxs)
    assert checks[0][-2:] == ("--prompt-file", "/run/inputs/prompts.txt")


def test_naming_listing_merges_identical_shapes_so_rare_ones_show():
    """Many identical decode calls must not crowd a prefill shape out of the agent's view."""
    from xe_forge.frontend import cli

    def op(rows, us):
        return SimpleNamespace(calls=1, device_us=us, kernel_symbols={"k": us}, framework_meta={},
                               args=[SimpleNamespace(shape=[rows, 896], dtype="float32")],
                               scalars=[], arg_names=["x"])  # fmt: skip

    shapes = cli._shapes([op(4, 10.0) for _ in range(20)] + [op(2048, 19.0)])
    assert [(s["calls"], s["us_per_call"]) for s in shapes] == [(20, 10.0), (1, 19.0)]


def test_capture_parse_refuses_a_dtype_name_the_bounds_cannot_size(tmp_path):
    unitrace = _exe(tmp_path / "unitrace", UNITRACE_STUB)
    launcher = _exe(
        tmp_path / "run.sh", (LAUNCHER % "").replace('"dtype": "float16"', '"dtype": "f16"', 1)
    )
    raw = tmp_path / "raw"
    assert (
        _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace", str(unitrace))[0] == 0
    )
    code, out = _tool("capture", "parse", str(raw), "-o", str(tmp_path / "capture.json"))
    assert code == 1 and "dtype 'f16'" in out, out


def test_precision_and_weights_parse_to_torch_dtypes():
    from xe_forge.frontend.dtypes import canonical, compute_dtype, parse_quantization

    assert canonical("bf16") == "bfloat16" and canonical("float8_e4m3fn") == "float8_e4m3fn"
    with pytest.raises(ValueError):
        canonical("f16")
    assert parse_quantization("auto") == (None, None)
    assert parse_quantization("int8") == (None, "int8")
    assert parse_quantization("awq:int4") == ("awq", "int4")
    assert parse_quantization("Q4_K_M") == (
        "Q4_K_M",
        None,
    )  # a scheme alone is recorded, not checked
    with pytest.raises(ValueError):
        parse_quantization("awq:i4")
    assert compute_dtype(["int8", "int32"], "float32") == "float32"


def test_a_template_variable_the_caller_did_not_pass_is_an_error():
    """A missing variable once rendered blank: every step prompt said `Write : {...}`."""
    from jinja2 import UndefinedError

    from xe_forge.claude.generator import render

    assert "captured.json" in render("frontend-resume.md.j2", answer="captured.json")
    with pytest.raises(UndefinedError):
        render("frontend-resume.md.j2")


def test_an_fp8_model_computes_in_bf16_and_its_gemms_in_fp8():
    """Block-scaled fp8 GEMMs (fp8 operands, fp32 scales) count as fp8, not as their scales;
    the model's compute dtype is still the bf16 the rest runs in (B70, Qwen3-1.7B-FP8)."""
    from xe_forge.frontend.dtypes import compute_dtype, observed

    def op(us, *dtypes):
        return SimpleNamespace(device_us=us, args=[None if d is None else
                                                   SimpleNamespace(dtype=d) for d in dtypes])  # fmt: skip

    shares = observed([op(76.0, "float8_e4m3fn", "float8_e4m3fn", None, "float32", "float32"),
                       op(24.0, "bfloat16", "float32")])  # fmt: skip
    assert shares == {"float8_e4m3fn": 0.76, "bfloat16": 0.24}
    assert compute_dtype(list(shares)) == "bfloat16"
    # int8 W8A8 GEMMs (int8 operands, fp32 scales) count as int8; an index does not count
    shares = observed([op(90.0, "int8", "int8", "float32", "float32"),
                       op(10.0, "int64", "bfloat16")])  # fmt: skip
    assert shares == {"int8": 0.9, "bfloat16": 0.1}
    assert compute_dtype(list(shares)) == "bfloat16"


@pytest.mark.parametrize("declared, code", [("auto", 1), ("fp16", 0), ("bf16", 1)])
def test_capture_parse_checks_the_declared_precision(tmp_path, declared, code):
    unitrace = _exe(tmp_path / "unitrace", UNITRACE_STUB)
    launcher = _exe(tmp_path / "run.sh", (LAUNCHER % "").replace(
        '"precision": "float16"', f'"precision": "{declared}"'))  # fmt: skip
    raw, cap = tmp_path / "raw", tmp_path / "capture.json"
    assert (
        _tool("capture", "run", str(launcher), "-o", str(raw), "--unitrace", str(unitrace))[0] == 0
    )
    got, out = _tool("capture", "parse", str(raw), "-o", str(cap))
    assert got == code, out
    assert json.loads(cap.read_text())["run"]["precision"]["compute"] == "float16"
    if declared == "bf16":
        assert "declared compute bfloat16, the trace ran 100% in float16" in out
    if declared == "auto":  # the launcher writes the dtype that ran, not the request
        assert "runtime.precision" in out


@pytest.mark.parametrize("weights, w_bytes, ok", [
    ("int8", 1.06, True), ("gptq:int4", 1.06, False),
    ("Q4_K_M", 1.06, False), ("auto", 1.06, False),  # no stored dtype named: nothing to check
    ("fp8:float8_e4m3fn", 2.0, False),  # more bytes than stored, and no op named as widening
    ("int8", 0.7, False),  # fewer bytes than the dtype stores
    ("k-quant rows packed as bytes:uint8", 0.7, True),  # uint8 also holds packed sub-byte values
    ("k-quant rows packed as bytes:uint8", 1.5, False),
    ("int8", None, True),  # before naming no GEMM's weight is known yet
])  # fmt: skip
def test_declared_weights_are_checked_against_bytes_per_weight_element(weights, w_bytes, ok):
    from xe_forge.skills.capture import _precision_problems

    run = {"runtime": {"precision": "bf16", "quantization": weights},
           "precision": {"compute": "bfloat16", "dtypes": {"bfloat16": 1.0}, "w_bytes": w_bytes}}  # fmt: skip
    assert (not _precision_problems(run)) is ok


@pytest.mark.parametrize("claim, w_bytes, ok", [
    (None, 2.0, False),  # GEMMs read bf16 and nobody says why: loaded wide
    ("aten::to", 2.0, True),  # the namer names the cast, which does read the stored fp8
    ("aten::linear", 2.0, False),  # an op that reads no fp8 is not what widened them
    ("aten::nope", 2.0, False),
    (None, 1.0, True),
    ("aten::to", 1.0, True),  # a claim the bytes do not need is still checked
    ("aten::linear", 1.0, False),
])  # fmt: skip
def test_weights_widened_on_the_fly_are_the_namers_claim_the_tool_verifies(claim, w_bytes, ok):
    from xe_forge.frontend.ir import CapturedOp, TensorArg
    from xe_forge.skills.capture import _precision_problems

    def op(name, dtype):
        return CapturedOp(id=name, framework_op=name, args=[TensorArg([16, 8], dtype)],
                          framework_meta={"name_key": name})  # fmt: skip

    run = {"runtime": {"precision": "bf16", "quantization": "fp8:float8_e4m3fn"},
           "model_facts": {"weights_widened_by": claim},
           "precision": {"compute": "bfloat16", "dtypes": {"bfloat16": 1.0}, "w_bytes": w_bytes}}  # fmt: skip
    ops = [op("aten::to", "float8_e4m3fn"), op("aten::linear", "bfloat16")]
    assert (not _precision_problems(run, named=True, ops=ops)) is ok


@pytest.mark.parametrize("weights, ok", [("int8", False), ("Q4_K_M", False), (None, False)])
def test_named_capture_with_declared_weights_no_gemm_read_is_a_problem(weights, ok):
    from xe_forge.skills.capture import _precision_problems

    run = {"runtime": {"precision": "bfloat16", "quantization": weights},
           "precision": {"compute": "bfloat16", "dtypes": {"bfloat16": 1.0}, "w_bytes": None}}  # fmt: skip
    assert (not _precision_problems(run, named=True)) is ok


def test_naming_checks_a_cost_on_shapes_beyond_the_ones_listed():
    from xe_forge.frontend import cli, naming

    def op(rows, us):
        return SimpleNamespace(calls=1, device_us=us, kernel_symbols={"k": us}, framework_meta={},
                               args=[SimpleNamespace(shape=[rows, 896], dtype="float32")],
                               scalars=[], arg_names=["x"])  # fmt: skip

    ops = [op(r, 100.0) for r in range(1, 13)] + [op(4096, 1.0)]  # the 13th, cheapest, refutes
    names = {"ops": {"K": {"cost": {"bytes": "ARG0_D0 * 1000000", "flops": "0"}}}}
    calib = {"bandwidth_gbs": 1000.0, "matmul_tflops": {"float32": 1.0}}
    assert not naming.refuted(names, {"K": {"shapes": cli._shapes(ops)}}, calib, 0.05)
    assert naming.refuted(names, {"K": {"shapes": cli._shapes(ops, top=None)}}, calib, 0.05)


def test_summary_states_the_declared_precision_and_what_ran(tmp_path):
    from xe_forge.frontend import collect

    run = {"runtime": {"precision": "bfloat16", "quantization": "fp8:float8_e4m3fn"},
           "precision": {"compute": "bfloat16", "w_bytes": 2.0}}  # fmt: skip
    (tmp_path / "capture.json").write_text(json.dumps({"run": run}))
    text = collect.collect(tmp_path, {"kernels": []}, []).read_text()
    assert ("Precision: compute bfloat16 (bfloat16 ran); quantization fp8:float8_e4m3fn (2.0 B per "
            "GEMM weight element read).") in text.splitlines()[2]  # fmt: skip
    (tmp_path / "capture.json").unlink()  # the fusion step's run dir has none
    assert "Precision" not in collect.collect(tmp_path, {"kernels": []}, []).read_text()


@pytest.mark.parametrize("speedup, mergeable", [(1.12, True), (None, False)])
def test_collect_offers_only_a_win_for_merge(tmp_path, speedup, mergeable):
    """A trial at parity changes nothing worth merging, even when its port passes."""
    from xe_forge.core.trial_manager import TrialManager
    from xe_forge.frontend import collect

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "base.py").write_text("x = 1\n")
    (ws / "t0.py").write_text("x = 2\n")
    mgr = TrialManager(ws / "trials")
    mgr.init("k", ws / "base.py")
    tid = mgr.save_trial("k", ws / "t0.py", strategy="try")
    mgr.record_result("k", tid, correctness="pass", speedup=speedup, baseline_us=10.0,
                      triton_us=10.0, verdict=None if speedup else "INDISTINGUISHABLE",
                      source="measured")  # fmt: skip
    (ws / "output").mkdir()
    (ws / "output" / "PORT.txt").write_text("kind: upstream\nstack check python: PASS\n")
    row = collect.collect_one(ws, "k", "v", tmp_path / "results")
    assert row["outcome"] == ("win" if speedup else "parity")
    assert row["mergeable"] is mergeable


def test_a_port_failing_its_stack_check_leaves_nothing_submit_ready(tmp_path):
    from xe_forge.core.trial_manager import TrialManager
    from xe_forge.frontend import collect

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "base.py").write_text("x = 1\n")
    (ws / "t0.py").write_text("x = 2\n")
    mgr = TrialManager(ws / "trials")
    mgr.init("k", ws / "base.py")
    tid = mgr.save_trial("k", ws / "t0.py", strategy="try")
    mgr.record_result("k", tid, correctness="pass", speedup=1.5, baseline_us=15.0,
                      triton_us=10.0, source="measured")  # fmt: skip
    (ws / "output").mkdir()
    (ws / "output" / "PORT.txt").write_text("kind: upstream\nstack check python: FAIL tests\n")
    for name in ("upstream.patch", "upstream.mbox", "PR.md"):
        (ws / "output" / name).write_text("x\n")
    row = collect.collect_one(ws, "k", "v", tmp_path / "results")
    out = Path(row["result"]) / "output"
    assert row["patches"] == [] and row["pr"] is None
    assert sorted(p.name for p in out.glob("*.rejected")) == [
        "PR.md.rejected", "upstream.mbox.rejected", "upstream.patch.rejected"]  # fmt: skip


@pytest.mark.parametrize("code_b, says", [(3, "does not parse"), (1, "does not run")])
def test_prove_tells_a_refused_parse_from_a_model_that_does_not_run(tmp_path, monkeypatch,
                                                                   code_b, says):  # fmt: skip
    """Arm B running with a capture the launcher cannot attribute is not a broken patch."""
    from xe_forge.frontend import agent, prove

    res = tmp_path / "results" / "k__v"
    (res / "output").mkdir(parents=True)
    (res / "output" / "upstream.patch").write_text("diff\n")
    (tmp_path / "results" / "summary.json").write_text(json.dumps([
        {"kernel": "k", "outcome": "win", "speedup": 1.5, "result": str(res),
         "patches": ["output/upstream.patch"]}]))  # fmt: skip
    (tmp_path / "launcher").mkdir()
    (tmp_path / "launcher" / "run.sh").write_text("#!/bin/bash\n")
    seen = {}

    def build(template, ctx, cwd, answer, python, turns):
        seen.update(ctx)
        return {"A": sys.executable, "B": str(_exe(tmp_path / "b-python", "#!/bin/bash\n"))}

    monkeypatch.setattr(agent, "run", build)

    def recapture(run_dir, out, python):
        if python != sys.executable:
            return code_b
        out.mkdir(parents=True)
        (out / "capture.json").write_text("{}")
        return 0

    got = prove.prove(tmp_path, recapture, sys.executable, 1, 5)
    assert says in got, got
    assert seen["launcher"] == tmp_path / "launcher" / "run.sh"  # the build agent holds it


# ── fuse ────────────────────────────────────────────────────────────────────


def _fusion_capture():
    """A norm (op-0, named rms) and a mul (op-1, aten) that follows it, at 4 and 512 tokens."""
    from xe_forge.frontend.ir import CapturedOp, CaptureRun, Naming, Workload

    def w(wid, op, name, us):
        return Workload(workload_id=wid, family="norm", dims={"T": "var", "H": 64},
                        dtypes=["bfloat16"], layout=[], attrs={}, calls=2, device_us=us,
                        share=us / 400, ops=[op], naming=Naming("kernel", name, "r", "sycl"),
                        var_axes={"T": {"512": {"calls": 1, "device_us": us - 10},
                                        "4": {"calls": 1, "device_us": 10}}})  # fmt: skip

    ops = [
        CapturedOp("op-0", "rms", [], device_us=200.0),
        CapturedOp("op-1", "mul", [], device_us=100.0),
    ]
    ws = [w("norm/a", "op-0", "rms", 200.0), w("mul/b", "op-1", "mul", 100.0)]
    return CaptureRun(run={"model": {"name": "m"}, "total_device_us": 400.0}, ops=ops, workloads=ws)


_CHAIN = '''"""rms (norm.cpp:10) then mul (model.py:20)."""
import torch
class Model(torch.nn.Module):
    def forward(self, x, w):
        return x * w
def get_init_inputs(T, H):
    return []
def get_inputs(T, H, dtype):
    return [torch.ones(T, H, dtype=dtype), torch.ones(H, dtype=dtype)]
'''


def _fusion(tmp_path, **over):
    (tmp_path / "repo").mkdir(exist_ok=True)
    (tmp_path / "refs").mkdir(exist_ok=True)
    (tmp_path / "refs" / "rms_mul_pytorch.py").write_text(over.pop("ref", _CHAIN))
    f = {"name": "rms_mul", "repo": "repo", "dsl": "sycl", "ops": ["op-0", "op-1"],
         "anchor": "op-0", "reference": "refs/rms_mul_pytorch.py", "why": "w"}  # fmt: skip
    return {"fusions": [{**f, **over}]}


def test_fuse_check_ranks_a_chain_by_its_time_after_the_kernels_wins(tmp_path):
    from xe_forge.skills import fuse

    problems, passed = fuse.check(_fusion(tmp_path), _fusion_capture(), {"rms": 4.0}, tmp_path)
    assert problems == []
    assert passed[0]["chain_us"] == 150.0  # 200 / 4 for the optimized norm + 100
    assert passed[0]["share"] == 0.375


def test_fuse_check_over_several_rows_wants_the_chain_in_every_row(tmp_path):
    """A chain named in one row of a merged capture would rank on that row's time alone."""
    import copy

    from xe_forge.skills import fuse

    cap = _fusion_capture()
    for o in cap.ops:
        o.framework_meta["row"] = 1
    for o in copy.deepcopy(cap.ops):  # row 2: the same ops, their own ids
        o.id, o.framework_meta["row"] = f"r02:{o.id}", 2
        cap.ops.append(o)
        next(w for w in cap.workloads if w.ops[0] == o.id[4:]).ops.append(o.id)
    problems, _ = fuse.check(_fusion(tmp_path), cap, {}, tmp_path)
    assert any("rows [1] only" in p for p in problems), problems
    every = _fusion(tmp_path, ops=["op-0", "op-1", "r02:op-0", "r02:op-1"])
    problems, passed = fuse.check(every, cap, {}, tmp_path)
    assert problems == [] and passed[0]["chain_us"] == 600.0


@pytest.mark.parametrize("over, says", [
    ({"ops": ["op-0", "op-9"]}, "op-9 is not a captured op"),
    ({"ops": ["op-0"]}, "two ops or more"),
    ({"anchor": "op-7"}, "the anchor is one of its ops"),
    ({"repo": "nowhere"}, "repository 'nowhere' not found"),
    ({"ref": _CHAIN.replace("def get_inputs(T, H, dtype)", "def get_inputs(T, dtype)").replace(
        "def get_init_inputs(T, H)", "def get_init_inputs(T)")}, "the anchor's dims"),
    ({"ref": _CHAIN.replace("def get_inputs(T, H, dtype)", "def get_inputs(T, H)")}, "the dtype"),
    ({"ref": "import torch\n"}, "defines no Model"),
])  # fmt: skip
def test_fuse_check_refuses_a_fusion_the_pipeline_cannot_build(tmp_path, over, says):
    from xe_forge.skills import fuse

    problems, passed = fuse.check(_fusion(tmp_path, **over), _fusion_capture(), {}, tmp_path)
    assert passed == [] and any(says in p for p in problems), problems


def _git_repo(path: Path) -> str:
    def git(*a):
        return subprocess.run(["git", "-C", str(path), *a], check=True, capture_output=True,
                              text=True).stdout.strip()  # fmt: skip

    path.mkdir()
    git("init", "-q")
    (path / "a.txt").write_text("a\n")
    git("add", "a.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base")
    return git("rev-parse", "HEAD")


def _winning_patch(results: Path, name: str, repo: Path, base: str, old: str, new: str) -> Path:
    out = results / name / "output"
    out.mkdir(parents=True)
    patch = out / "upstream.patch"
    patch.write_text(f"--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-{old}\n+{new}\n")
    (out / "PORT.txt").write_text(f"kind: upstream\noutput/upstream.patch:\n  repository: {repo}\n"
                                  f"  base commit: {base}\n")  # fmt: skip
    return patch


def test_fusions_build_on_the_kernels_winning_patches_applied_in_order(tmp_path):
    from xe_forge.frontend import fuse

    base = _git_repo(tmp_path / "origin")
    p1 = _winning_patch(tmp_path / "results", "k1", tmp_path / "origin", base, "a", "b")
    p2 = _winning_patch(tmp_path / "results", "k2", tmp_path / "origin", base, "b", "c")
    stacked = fuse.stack([p1, p2], tmp_path / "stacked")
    clone = Path(stacked[str(tmp_path / "origin")])
    assert (clone / "a.txt").read_text() == "c\n"
    made = json.loads((tmp_path / "stacked" / "STACK.json").read_text())
    assert made[0]["base"] == base and made[0]["patches"] == [str(p1), str(p2)]
    assert (tmp_path / "origin" / "a.txt").read_text() == "a\n"  # the origin is untouched


def test_prove_applies_fusions_after_the_kernels_and_names_their_stack(tmp_path, monkeypatch):
    from xe_forge.frontend import agent, prove

    rows = {}
    for where in ("results", "fuse/results"):
        res = tmp_path / where / "k__v"
        (res / "output").mkdir(parents=True)
        (res / "output" / "upstream.patch").write_text("diff\n")
        rows[where] = res
        (tmp_path / where / "summary.json").write_text(json.dumps([
            {"kernel": "k", "outcome": "win", "speedup": 1.5, "result": str(res),
             "patches": ["output/upstream.patch"]}]))  # fmt: skip
    (tmp_path / "fuse" / "stacked").mkdir()
    (tmp_path / "fuse" / "stacked" / "STACK.json").write_text("[]")
    seen = {}

    def build(template, ctx, cwd, answer, python, turns):
        seen.update(ctx)
        return {"error": "stop here"}

    monkeypatch.setattr(agent, "run", build)
    prove.prove(tmp_path, None, sys.executable, 1, 5)
    assert seen["patches"] == [rows["results"] / "output/upstream.patch",
                               rows["fuse/results"] / "output/upstream.patch"]  # fmt: skip
    assert seen["stack"] == tmp_path / "fuse" / "stacked" / "STACK.json"


def test_a_fusion_workspace_gets_its_chain_reference_and_integration_repos(tmp_path):
    from xe_forge.frontend.cli import xe_forge_command

    entry = {"name": "f", "dsl": "sycl", "spec": "s.yaml", "reference": "/r/f_pytorch.py",
             "integration_repos": ["/i/vllm"]}  # fmt: skip
    opts = SimpleNamespace(engine="claude", device="xpu", max_turns=5, compiler_flags=None,
                           passthrough=[])  # fmt: skip
    cmd = xe_forge_command(entry, "bench", tmp_path, tmp_path / "ws", opts)
    assert cmd[cmd.index("--reference") + 1] == "/r/f_pytorch.py"
    assert cmd[cmd.index("--integration-repo") + 1] == "/i/vllm"
    assert "--unitrace" in cmd  # every workspace profiles; a passed-through --no-unitrace wins


def test_optimize_refuses_without_unitrace_unless_disabled(tmp_path, monkeypatch):
    from xe_forge.frontend import cli

    (tmp_path / "kernels.yaml").write_text(json.dumps({"kernels": []}))
    monkeypatch.setenv("UNITRACE_BIN", str(tmp_path / "missing-unitrace"))
    opts = SimpleNamespace(
        kernel_repos=str(tmp_path), engine="dspy-agent", only=None, passthrough=[]
    )
    with pytest.raises(SystemExit, match="profiling needs unitrace"):
        cli.optimize(tmp_path / "kernels.yaml", tmp_path, opts)
    opts.passthrough = ["--no-unitrace"]
    assert cli.optimize(tmp_path / "kernels.yaml", tmp_path, opts) == []


def test_optimize_keeps_a_workspace_that_finished(tmp_path, monkeypatch):
    from xe_forge.frontend import cli

    ws = tmp_path / "workspaces" / "k__bench"
    ws.mkdir(parents=True)
    manifest.sidecar(ws, ".status.json").write_text(json.dumps({"exit_code": 0}))
    (tmp_path / "kernels.yaml").write_text(json.dumps({"kernels": [
        {"name": "k", "repo": "r", "dsl": "sycl", "enabled": True, "spec": "k.yaml",
         "variants": ["bench"]}]}))  # fmt: skip
    monkeypatch.setattr(cli.subprocess, "call", lambda *a, **k: pytest.fail("ran it again"))
    opts = SimpleNamespace(kernel_repos=str(tmp_path), engine="dspy-agent", only=None,
                           passthrough=["--no-unitrace"])  # fmt: skip
    assert cli.optimize(tmp_path / "kernels.yaml", tmp_path, opts) == [("k", "bench")]


def test_a_dtype_without_a_calibrated_peak_is_bounded_at_the_fastest_and_noted():
    from xe_forge.frontend.calibrate import peak_of, unpeaked_note

    tflops, ctx = {"bfloat16": 150.0, "int8": 280.0}, {}
    assert peak_of(tflops, "bfloat16", ctx) == 150.0 and ctx == {}
    assert peak_of(tflops, "float32", ctx) == 280.0  # still a lower bound on the time
    assert peak_of(tflops, None, ctx) == 280.0 and ctx == {"unpeaked": {"float32"}}
    (note,) = unpeaked_note(tflops, ctx)
    assert note.startswith("float32 has no matmul peak") and "int8, 280.0" in note


def test_a_matmul_dtype_held_exactly_in_a_faster_one_takes_its_peak():
    from xe_forge.frontend.calibrate import peaks

    calib = {"bandwidth_gbs": 500, "matmul_tflops": {"bfloat16": 156.2, "float16": 145.5,
                                                     "int8": 285.6, "float8_e4m3fn": 68.1}}  # fmt: skip
    bw, tflops = peaks(calib)
    assert bw == 500 and tflops["float8_e4m3fn"] == 156.2 and tflops["int8"] == 285.6
    assert tflops["float8_e5m2"] == 156.2  # unmeasured, still never slower than bf16
    assert peaks({"matmul_tflops": {"float8_e4m3fn": 68.1}})[1] == {"float8_e4m3fn": 68.1}


def test_rows_replace_batch_and_lengths(tmp_path):
    from xe_forge.frontend import cli

    f = tmp_path / "rows.yaml"
    f.write_text("rows:\n - {batch: 1, input_len: 8, output_len: 8, weight: 1}\n")
    with pytest.raises(SystemExit):
        cli.main(["run", "-o", str(tmp_path), "--framework", "x", "--model", "m",
                  "--framework-python", "py", "--rows", str(f), "--batch", "2"])  # fmt: skip


@pytest.mark.parametrize("extra", [
    ["--prompt", "a cat"],                                   # a prompt is vision's
    ["--workload", "vision", "--kv-cache", "float8_e4m3fn"],  # no KV cache in a diffusion model
    ["--workload", "vision", "--prompt-file", "p.txt"],      # token prompts are text's
])  # fmt: skip
def test_run_refuses_the_flags_of_the_other_workload(tmp_path, extra):
    from xe_forge.frontend import cli

    with pytest.raises(SystemExit):
        cli.main(["run", "-o", str(tmp_path), "--framework", "x", "--model", "m",
                  "--framework-python", "py", *extra])  # fmt: skip


def test_a_vision_prompt_is_the_captures_identity_and_reaches_its_agents():
    from types import SimpleNamespace

    from xe_forge.claude.generator import render
    from xe_forge.frontend import cli

    a = SimpleNamespace(workload="vision", batch=1, steps=4, height=64, width=64, frames=1,
                        input_image=[], prompt="a cat", negative_prompt=None)  # fmt: skip
    want = cli.workload(a)
    assert want["prompt"] == "a cat" and cli._same_workload(want, dict(want))
    assert not cli._same_workload(want, {**want, "prompt": cli.VISION_PROMPT})
    ctx = dict(model="m", framework="fw", python="py", cache="/c", inputs={}, precision="auto",
               quantization="auto", kv_cache="auto", refused=[], answer="a.json",
               framework_notes=[], workload="vision", runtime_keys=cli.WORKLOADS["vision"],
               repos="/r", what="x", reason="y", ability=None, reference=None,
               ability_fallback=None, abilities=None, **want)  # fmt: skip
    capture = render("frontend-capture.md.j2", **ctx)
    assert 'The prompt is "a cat"' in capture and '"prompt", "negative_prompt"' in capture
    assert "the negative prompt" not in capture  # none given
    # None given is an empty one, never the pipeline's own default (SGLang LTX-2.5 has a long
    # one; the capture recorded it and was refused after 2.5 h, 12-09).
    flat = " ".join(capture.split())
    assert 'there is no negative prompt: pass an empty one (`""`)' in flat
    assert "not the pipeline's own default" in flat
    assert '"no blur"' in render("frontend-capture.md.j2", **{**ctx, "negative_prompt": "no blur"})
    # What the steps repeat is named when the mode said, and never assumed to be a transformer.
    assert "over the same\ndenoising model" in capture and "transformer" not in capture.split(
        "This workload repeats")[1][:120]  # fmt: skip
    of = render("frontend-capture.md.j2", **{**ctx, "steps_of": "diffusion decoder"})
    assert "4 denoising steps of the diffusion decoder." in of
    assert "over the same\ndiffusion decoder" in of
    assert 'with the prompt "a cat"' in render("frontend-patch.md.j2", **ctx, missing="op")


def _kv_op(dtype, kv_args=("cache",)):
    from xe_forge.frontend.ir import CapturedOp, TensorArg

    return CapturedOp("op-0", "attn", [TensorArg([4, 64], "bfloat16"), TensorArg([9, 64], dtype)],
                      framework_meta={"arg_names": ["q", "cache"],
                                      "named": {"kv_args": list(kv_args)}})  # fmt: skip


@pytest.mark.parametrize("declared, held, kv_args, bad", [
    ("float8_e4m3fn", "uint8", ("cache",), False),         # a byte container of its size
    ("float8_e4m3fn", "float8_e4m3fn", ("cache",), False),
    ("float8_e4m3fn", "bfloat16", ("cache",), True),       # declared fp8, ran bf16
    ("bfloat16", "float16", ("cache",), True),             # same size, another dtype
    ("float8_e5m2", "float8_e4m3fn", ("cache",), True),
    ("float8_e4m3fn", "bfloat16", (), False),              # none named: nothing to check
    ("auto", "bfloat16", ("cache",), False),
    ("float8_e4m3fn", None, ("cache",), False),            # no dtype: skipped
    ("int2", "uint8", ("cache",), False),                  # sub-byte: packed in a byte
    ("uint4", "int8", ("cache",), False),
    ("int2", "int4", ("cache",), True),
    ("bfloat16", "uint8", ("cache",), True),               # a byte cannot hold two
])  # fmt: skip
def test_declared_kv_cache_against_the_named_cache_arguments(declared, held, kv_args, bad):
    from xe_forge.skills.capture import _kv_problems

    got = _kv_problems({"runtime": {"kv_cache": declared}}, [_kv_op(held, kv_args)])
    assert bool(got) == bad, got


def test_sub_byte_dtypes_are_dtypes_at_bits_over_eight():
    from xe_forge.frontend.dtypes import canonical, parse_quantization, storage_bytes, tensor_bytes

    for s in ("", "u"):
        for b in range(1, 8):
            assert storage_bytes(canonical(f"{s}int{b}")) == b / 8
    assert parse_quantization("hqq:int2") == ("hqq", "int2")
    assert tensor_bytes([4096, 4096], "int2") == 4096 * 4096 / 4
    with pytest.raises(ValueError):
        canonical("int9")


@pytest.mark.parametrize("weights, w_bytes, ok", [
    ("hqq:int2", 0.25, True),
    ("hqq:int2", 0.375, True),    # an fp16 scale and zero per 32
    ("hqq:int2", 0.5, False),     # int4's bytes: not int2
    ("hqq:int2", 0.2, False),     # fewer bytes than int2 stores
    ("gptq:int4", 0.53, True),    # 4-bit and wider keep the quarter
    ("gptq:int4", 0.7, False),
    ("int8", 1.25, True), ("int8", 1.3, False),
])  # fmt: skip
def test_sub_byte_weights_allow_their_scales_and_not_a_wider_format(weights, w_bytes, ok):
    from xe_forge.skills.capture import _precision_problems

    run = {"runtime": {"precision": "bf16", "quantization": weights},
           "precision": {"compute": "bfloat16", "dtypes": {"bfloat16": 1.0}, "w_bytes": w_bytes}}  # fmt: skip
    assert (not _precision_problems(run)) is ok, _precision_problems(run)


def test_a_generic_store_writing_other_state_too_holds_the_cache_in_some_call():
    """aten::index_put_ writes the fp8 cache and a bf16 conv state: the call order (time)
    decides nothing; a launcher whose every call holds bf16 still fails."""
    from xe_forge.skills.capture import _kv_problems

    run = {"runtime": {"kv_cache": "float8_e4m3fn"}}
    assert _kv_problems(run, [_kv_op("bfloat16"), _kv_op("uint8")]) == []
    assert _kv_problems(run, [_kv_op("bfloat16"), _kv_op("bfloat16")])


def test_kv_args_must_name_the_ops_arguments(tmp_path):
    from xe_forge.frontend import naming

    (tmp_path / "repo").mkdir()
    listing = {"op": {"args": [{"name": "q"}, {"name": "cache"}], "dims": {}}}
    entry = {"route": "kernel", "name": "k", "repo": "repo", "dsl": "sycl"}
    good = {"ops": {"op": {**entry, "kv_args": ["cache"]}}}
    assert naming.validate(good, listing, tmp_path) == []
    for bad in (["key_cache"], "cache", []):
        problems = naming.validate({"ops": {"op": {**entry, "kv_args": bad}}}, listing, tmp_path)
        assert any("kv_args" in p and "['cache', 'q']" in p for p in problems)  # what it can be


@pytest.mark.parametrize("kv_args, says", [
    ({"store.cache": ["uint8"]}, "KV cache float8_e4m3fn (checked on 1 named cache arguments)."),
    ({}, "(not checked: no op names it)")])  # fmt: skip
def test_summary_states_the_declared_kv_cache_and_whether_it_was_checked(tmp_path, kv_args,
                                                                          says):  # fmt: skip
    from xe_forge.frontend import collect

    run = {"runtime": {"precision": "bfloat16", "quantization": "auto", "kv_cache": "float8_e4m3fn"},
           "precision": {"compute": "bfloat16", "w_bytes": 2.0, "kv_args": kv_args}}  # fmt: skip
    (tmp_path / "capture.json").write_text(json.dumps({"run": run}))
    assert says in collect.collect(tmp_path, {"kernels": []}, []).read_text().splitlines()[2]


def test_capture_prompt_carries_the_kv_cache_and_run_refuses_a_bad_one(tmp_path):
    from xe_forge.claude.generator import render
    from xe_forge.frontend import cli

    text = render("frontend-capture.md.j2", model="m", framework="fw", python="py", batch=1,
                  workload="text", runtime_keys=cli.WORKLOADS["text"], framework_notes=[],
                  input_len=4, output_len=2, cache="/c", inputs={}, precision="auto",
                  quantization="auto", kv_cache="float8_e4m3fn", refused=[], answer="a.json")  # fmt: skip
    assert "the KV cache\nstored as float8_e4m3fn" in text and '"float8_e4m3fn" verbatim' in text
    with pytest.raises(SystemExit):
        cli.main(["run", "-o", str(tmp_path), "--framework", "x", "--model", "m",
                  "--framework-python", "py", "--kv-cache", "fp7"])  # fmt: skip


def _stage_named(rec: dict, name: str) -> dict:
    return next(s for s in rec["stages"] if s["stage"] == name)


def _latent(d: Path, arr) -> Path:
    import numpy as np

    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "latent_step1.npy", arr)
    return d


def test_quality_passes_byte_identical_arms(tmp_path):
    import numpy as np

    from xe_forge.frontend import quality

    x = np.arange(16, dtype=np.float32)
    rec = quality.quality(
        tmp_path, {"A": [], "B": []}, {"A": [_latent(tmp_path / "a", x)], "B": [_latent(tmp_path / "b", x)]}
    )  # fmt: skip
    assert rec["verdict"] == "identical"
    assert json.loads((tmp_path / "quality.json").read_text())["verdict"] == "identical"


@pytest.mark.parametrize(
    "scale, verdict",
    [(1.0, "pass"), (100.0, "fail")],  # B as close to the reference as A, and far worse
)
def test_quality_judges_the_gate_against_a_float32_reference(tmp_path, scale, verdict):
    import numpy as np

    from xe_forge.frontend import quality

    rng = np.random.default_rng(0)
    ref = rng.standard_normal((4, 16)).astype(np.float32)
    (tmp_path / "reference").mkdir()
    np.save(tmp_path / "reference" / "step1.npy", ref)
    a = _latent(tmp_path / "a", ref + rng.standard_normal(ref.shape) * 1e-3)
    b = _latent(tmp_path / "b", ref + rng.standard_normal(ref.shape) * 1e-3 * scale)
    rec = quality.quality(tmp_path, {"A": [], "B": []}, {"A": [a], "B": [b]})
    assert rec["verdict"] == verdict
    assert "float32 reference" in _stage_named(rec, "step1")["why"]


def test_quality_without_a_reference_uses_the_absolute_convention(tmp_path):
    """No reference: A against B, judged by the stage's documented limits, and said to be so."""
    import numpy as np

    from xe_forge.frontend import quality

    base = np.ones((8, 8), dtype=np.float32)
    a = _latent(tmp_path / "a", base)
    near = _latent(tmp_path / "b", base * (1 + 1e-5))
    far = _latent(tmp_path / "c", base * 2)
    assert quality.quality(tmp_path, {"A": []}, {"A": [a], "B": [near]})["verdict"] == "pass"
    rec = quality.quality(tmp_path, {"A": []}, {"A": [a], "B": [far]})
    assert rec["verdict"] == "fail"
    assert "convention" in _stage_named(rec, "step1")["why"]


def test_quality_lets_the_worst_gate_stage_decide(tmp_path):
    """A byte-identical prompt embedding must not cover a bad step-1 latent."""
    import numpy as np

    from xe_forge.frontend import quality

    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        np.save(d / "prompt_embeds.npy", np.ones((2, 8), dtype=np.float32))
    np.save(a / "latent_step1.npy", np.ones((4, 4), dtype=np.float32))
    np.save(b / "latent_step1.npy", np.ones((4, 4), dtype=np.float32) * 3)
    rec = quality.quality(tmp_path, {"A": []}, {"A": [a], "B": [b]})
    assert _stage_named(rec, "prompt")["verdict"] == "identical"
    assert _stage_named(rec, "step1")["verdict"] == "fail"
    assert rec["verdict"] == "fail"


def test_the_reference_a_patch_is_measured_against_depends_on_what_was_missing():
    """A missing architecture is not measured against the patch's own pipeline.

    The rule docs/VISION.md states: a missing pipeline is measured against diffusers, a
    missing op against the framework's own plain-torch path. The template could only state
    the second, because the capture's `unsupported` kind never reached it -- so a patch that
    added a whole pipeline compared itself against itself with SDPA attention, and reported
    the result as an op gain (runs/sglang-pixart-sigma 0.945, sglang-cogvideox-2b 1.038).
    """
    from xe_forge.claude.generator import render

    ctx = {"model": "m", "framework": "fw", "python": "py", "cache": "/c", "inputs": {}, "precision": "auto",
               "quantization": "auto", "kv_cache": "auto", "refused": [], "answer": "a.json",
               "framework_notes": [], "workload": "vision", "repos": "/r", "what": "x", "reason": "y",
               "batch": 1, "steps": 4, "height": 64, "width": 64, "frames": 1, "input_image": [],
               "prompt": "a cat", "negative_prompt": None, "reference": None,
               "ability_fallback": None, "abilities": None}  # fmt: skip

    pipeline = render("frontend-patch.md.j2", **ctx, missing="model")
    assert "diffusers backend" in pipeline
    assert "compares your patch against" in pipeline  # wrapped: "... against\n itself"
    assert "custom_ops" not in pipeline, "a missing architecture has no op to switch off"

    op = render("frontend-patch.md.j2", **ctx, missing="op")
    assert "plain-torch path" in op and "custom_ops" in op
    assert "diffusers backend" not in op

    # Neither may offer the one-step wall times as a speed figure.
    for text in (pipeline, op):
        assert "op gain" not in text
        assert "load-dominated" in text


def test_patch_check_judges_vision_against_the_native_path(tmp_path):
    """No tokens: the reference is generate.sh under XE_FORGE_NATIVE.

    The pair's wall times are recorded as a load-dominated check ratio, never as an op
    gain: they come from the correctness run, which is one step by default and includes
    loading the model.
    """
    from xe_forge.skills import patch

    work = tmp_path / "patch-1"
    work.mkdir()
    (work / "generate.sh").write_text(
        "set -e\n"
        'python3 -I -c "\n'
        "import os, numpy as np\n"
        "out = os.environ['OUT']\n"
        "native = os.environ.get('XE_FORGE_NATIVE') == '1'\n"
        "bad = native and os.environ.get('BREAK') == '1'\n"
        "np.save(out + '/prompt_embeds.npy', np.ones((2, 4), dtype=np.float32))\n"
        "np.save(out + '/latent_step1.npy', np.full((4, 4), 3.0 if bad else 1.0, np.float32))\n"
        '"\n'
    )

    def patched_out(d: Path) -> Path:
        d.mkdir()
        assert subprocess.run(["bash", str(work / "generate.sh")], cwd=work,
                              env={**os.environ, "OUT": str(d)}).returncode == 0  # fmt: skip
        return d

    rec: dict = {"patched_s": 1.0}
    assert patch._by_native(work, sys.executable, patched_out(tmp_path / "got"), rec) == []
    assert rec["quality"]["verdict"] == "identical"
    assert "op_gain" not in rec, "a one-step wall time is not an op gain"
    assert "check_ratio" in rec and json.loads((work / "quality.json").read_text())
    # The record must name the arm it really compared against, which depends on what was
    # missing: an architecture is referenced against the framework's diffusers backend.
    assert "plain-torch path" in rec["reference"]
    as_model: dict = {"patched_s": 1.0}
    assert patch._by_native(work, sys.executable, patched_out(tmp_path / "got_model"),
                            as_model, missing="model") == []  # fmt: skip
    assert "diffusers backend" in as_model["reference"]

    # Now the native path disagrees: the patch must fail its own gate.
    os.environ["BREAK"] = "1"
    try:
        rec2: dict = {"patched_s": 1.0}
        problems = patch._by_native(work, sys.executable, patched_out(tmp_path / "got2"), rec2)
    finally:
        del os.environ["BREAK"]
    assert problems and "does not match" in problems[0]
    assert _stage_named(rec2["quality"], "step1")["verdict"] == "fail"


def test_every_claude_session_lifts_the_background_ceiling(monkeypatch):
    # A kernel session's benchmark was stopped at headless claude's own ceiling, before its
    # watchdog could print a verdict (micro_sdpa, B70); frontend and kernel sessions share it.
    from xe_forge.engines.claude_engine import claude_env
    from xe_forge.frontend.agent import TIMEOUT

    config = SimpleNamespace(llm=SimpleNamespace(api_base=None, api_key=None, model=None))
    monkeypatch.delenv("CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS", raising=False)
    assert claude_env(config)["CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"] == str(TIMEOUT * 1000)
    monkeypatch.setenv("CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS", "5")
    assert claude_env(config)["CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"] == "5"  # the caller's wins


def test_a_port_back_is_its_commits_with_a_pr_carrying_the_measured_numbers(tmp_path, monkeypatch):
    from xe_forge.core.trial_manager import TrialManager
    from xe_forge.skills import upstream

    repo = tmp_path / "kernels"
    _git_repo(repo)
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    mgr = TrialManager(ws / "trials")
    (ws / "base.cpp").write_text("// baseline\n")
    mgr.init("k", ws / "base.cpp")
    (ws / "t.cpp").write_text("// faster\n")
    tid = mgr.save_trial("k", ws / "t.cpp", strategy="tile 64")
    mgr.record_result(
        "k",
        tid,
        correctness="pass",
        baseline_us=20.0,
        triton_us=10.0,
        speedup=2.0,
        source="measured",
    )
    args = SimpleNamespace(
        kernel_name="k", kind="upstream", notes="", stack="", trials_dir="trials"
    )
    upstream._clone(SimpleNamespace(repo=str(repo), name=None, rev=None))
    clone = ws / "upstream"

    def git(*a):
        subprocess.run(["git", "-C", str(clone), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                       check=True, capture_output=True)  # fmt: skip

    (clone / "a.txt").write_text("b\n")
    assert upstream._patch(args) == 1  # uncommitted: no patch would carry it
    git("commit", "-qam", "Tile the loop by 64")
    assert upstream._patch(args) == 1  # no PR.md yet
    (ws / "output").mkdir(exist_ok=True)
    (ws / "output" / "PR.md").write_text("Tile the loop.\n")
    assert upstream._patch(args) == 0
    assert "+b" in (ws / "output" / "upstream.patch").read_text()
    assert "Subject: [PATCH] Tile the loop by 64" in (ws / "output" / "upstream.mbox").read_text()
    pr = (ws / "output" / "PR.md").read_text()
    assert "| baseline (us) | 20.0 |" in pr and "| speedup | 2.0 |" in pr
    upstream._clone(SimpleNamespace(repo=str(repo), name=None, rev=None))  # reused after a commit
    assert upstream._patch(args) == 0 and (ws / "output" / "PR.md").read_text() == pr


def test_vision_run_reaches_its_first_check(tmp_path):
    """A vision run must get through argument handling without touching an agent.

    `given` holds the row keys (batch, input_len, output_len) read off the namespace, and a
    walrus in the vision branch rebound it to the list of text-only flags. On a vision run
    that list is empty, so nothing was raised and `given` was left as [] -- then
    `given.items()` raised AttributeError before the capture agent started. Every vision run
    died there and no test covered it.

    The missing input image is the first check past that point and it needs no agent, no GPU
    and no model, which is what makes it usable as the probe.
    """
    out = subprocess.run(
        [sys.executable, "-m", "xe_forge.cli", "run", "--framework", "vllm-omni",
         "--workload", "vision", "--model", "X", "--framework-python", "/bin/false",
         "-o", str(tmp_path / "run"), "--steps", "20", "--height", "1024", "--width", "1024",
         "--frames", "1", "--batch", "1", "--input-image", str(tmp_path / "absent.png")],
        capture_output=True, text=True, timeout=600,
    )  # fmt: skip
    assert "AttributeError" not in out.stderr, out.stderr[-600:]
    assert "no such input file" in out.stderr
    assert out.returncode == 1


def test_no_prompt_is_the_same_whether_none_or_empty():
    """A capture is not a different workload because it recorded '' where the CLI held None.

    The CLI leaves --negative-prompt None when it is not given. A launcher records the empty
    string it really passed, because the pipeline wants a string. Comparing them raw refused
    a fresh PixArt-Sigma capture that had already passed its patch gate and parsed at 99.99%
    attribution, with "is a capture of {...'negative_prompt': ''...}, not {...None...};
    remove it to capture again".
    """
    from xe_forge.frontend.cli import _same_workload

    want = {"framework": "vllm-omni", "steps": 20, "prompt": "a fox", "negative_prompt": None}
    assert _same_workload(want, {**want, "negative_prompt": ""})
    assert _same_workload({**want, "negative_prompt": ""}, want)
    # A real negative prompt still has to match.
    assert not _same_workload(want, {**want, "negative_prompt": "blurry"})
    # And a field that is not a prompt keeps comparing exactly: 0 is not None.
    assert not _same_workload({**want, "steps": None}, {**want, "steps": 0})


# ── abilities ───────────────────────────────────────────────────────────────


def test_the_abilities_agent_is_told_names_fail_in_both_directions():
    """Pairing the two sides by class name is unreliable, so the prompt says why.

    A framework naming every entry point after the model family pairs with nothing even
    where it serves the mode, and an ability that is really a set of inputs has no class to
    pair at all. The prompt states both as the general problem: it must not name a project,
    a model or a past run of this step, because none of those is true of the next pair of
    trees it is pointed at.
    """
    from xe_forge.claude.generator import render

    text = render(
        "frontend-abilities.md.j2",
        model="Lightricks/LTX-2.5-Diffusers",
        framework="vllm-omni",
        python="/p/py",
        answer="abilities.json",
        target="../vllm-omni/vllm_omni",
        reference="repos/LTX-2",
        reference_repo=None,
        repos="repos",
        filter="ltx",
        mode="both",
        previous=None,
    )
    assert "over-report what is missing" in text and "under-report it" in text
    assert "Reading the code is what decides" in text
    # Defined is not served, and a control can sit in one of three places on the target side.
    assert "Defined is not served" in text
    assert "request body, a start-up flag, or a fixed default" in text
    # No clone instruction when the reference is already on disk.
    assert "git clone" not in text

    # Rendered with placeholder sides, nothing of ours may remain: an instruction naming a
    # project, a model or a tool of this repo is false for the next pair of trees.
    neutral = render(
        "frontend-abilities.md.j2",
        model="MODEL", framework="FRAMEWORK", python="PY", answer="A.json",
        target="TARGET", reference="REFERENCE", reference_repo=None, repos="REPOS",
        filter="", mode="both", previous="PREV.json",
    )  # fmt: skip
    # The one tool it is told to run is the gate on its names; nothing else of ours.
    neutral = neutral.replace("xe-forge-skill abilities check", "")
    for name in ("LTX", "SGLang", "vllm", "sglang", "Lightricks", "xe-forge", "Xe-Forge"):
        assert name not in neutral, name


def test_the_abilities_command_takes_the_two_halves_and_an_optional_reference():
    """A reference-less sweep is a narrower question, not a missing argument.

    With no implementation by the model's own authors to read, the fallback is the only
    source of rows and the only thing that could judge a port of one. That is worth doing --
    it still finds modes the target cannot be asked for -- so it must not be refused, and
    the prompt has to say what is missing instead of letting the agent fill the gap.
    """
    from xe_forge.claude.generator import render
    from xe_forge.frontend.cli import COMMANDS, main

    assert "abilities" in COMMANDS
    base = {"mode": "sweep", "previous": None, "model": "M", "framework": "FW", "python": "PY",
                "answer": "A.json", "target": "T", "repos": "REPOS", "filter": "fam"}  # fmt: skip
    without = render("frontend-abilities.md.j2", reference=None, reference_repo=None, **base)
    assert "none was given" in without and "One source of abilities" in without
    assert "Two sources of abilities" not in without
    # And it is told not to go looking for one, since nobody could reproduce that choice.
    assert "Do not go and find one" in without
    with_ref = render("frontend-abilities.md.j2", reference="R", reference_repo=None, **base)
    assert "Two sources of abilities" in with_ref
    # The whole job is the default: nothing is passed to get a swept and checked list.
    with pytest.raises(SystemExit) as exc:
        main(["abilities", "-o", "/tmp/x", "--model", "m", "--framework", "f",
              "--framework-python", "p", "--target", "t", "--reference", "r",
              "--sweep-only", "--verify", "some.json"])  # fmt: skip
    assert "opposite halves" in str(exc.value)


def test_a_verify_run_carries_the_digest_of_an_answer_not_the_answer():
    """Handing a pass its predecessor's prose cost 4.5x the wall clock for the same work.

    Measured on the LTX runs: 83-107 tool calls in 12-13 min when the pass carried nothing,
    the same ~100 calls in 59+ min when a 44 kB answer rode in context on every call. The
    claim and the cited lines are what checking needs; the argument is not.
    """
    import json

    from xe_forge.claude.generator import render
    from xe_forge.frontend.abilities import digest

    answer = {
        "abilities": [
            {
                "name": "A2Vid",
                "state": "absent",
                "needs_weights": "none",
                "reference": "a2vid.py:111",
                "target_seams": ["ltx2_runtime.py:760"],
                "evidence": "x" * 4000 + " cited ltx2_denoise.py:195 and ltx2_guidance.py:319",
            }
        ],
        "pick": "A2Vid",
        "unsettled": ["something: open"],
    }
    small = digest(answer)
    assert len(json.dumps(small)) < len(json.dumps(answer)) / 4
    row = small["rows"][0]
    assert row["name"] == "A2Vid" and row["state"] == "absent"
    # The lines survive; the prose does not.
    assert "ltx2_denoise.py:195" in row["cited"] and "ltx2_runtime.py:760" in row["cited"]
    assert not any("x" * 50 in str(v) for v in row.values())

    base = {"model": "m", "framework": "fw", "python": "/p", "answer": "abilities.json", "target": "/t",
                "reference": "/r", "reference_repo": None, "repos": "repos",
                "filter": "ltx"}  # fmt: skip
    # A sweep carries no earlier answer at all, and a verify does not sweep or rank.
    sweep = render("frontend-abilities.md.j2", mode="sweep", previous=None, **base)
    verify = render("frontend-abilities.md.j2", mode="verify", previous="/d.json", **base)
    assert "by route" in sweep and "check it, do not trust it" not in sweep
    assert "by route" not in verify and "Rank them" not in verify and '"checked"' in verify
    assert len(verify) < len(sweep)


def test_both_is_two_sessions_joined_not_one_session_doing_twice_the_work():
    """One session sweeping and checking cost 4.5x a sweep for the same hundred tool calls.

    The cost was the earlier answer riding in context on every model call, not the reading.
    So `both` is a sweep session, a check session, and a join done in code -- and the join
    is what makes a corrected list exist as a file instead of in a reader's head.
    """
    from xe_forge.frontend.abilities import merge

    swept = {
        "pick": "A2Vid",
        "routes": {"argument surface": "most of it"},
        "abilities": [
            {"name": "A2Vid", "state": "absent", "rank": 1, "evidence": "a2vid.py:111"},
            {"name": "refine_audio", "state": "served", "evidence": "recipes.py:315"},
        ],
    }
    checked = {
        "checked": [
            {
                "name": "refine_audio",
                "verdict": "corrected",
                "was": "served",
                "is": "hard-coded off at recipes.py:315",
                "cited_ok": False,
            },
            {"name": "A2Vid", "verdict": "confirmed", "cited_ok": True},
            {"name": "a row from an older list", "verdict": "confirmed"},
        ]
    }
    got = merge(swept, checked)
    rows = {r["name"]: r for r in got["abilities"]}
    # The corrected row keeps its sweep evidence and gains the correction beside it. The
    # state is not rewritten: a verdict says the claim was wrong, not what is right instead.
    assert rows["refine_audio"]["checked"] == "corrected"
    assert rows["refine_audio"]["was"] == "served"
    assert rows["refine_audio"]["state"] == "served"
    assert rows["refine_audio"]["citations_suspect"] is True
    assert rows["A2Vid"]["checked"] == "confirmed"
    assert "citations_suspect" not in rows["A2Vid"]
    # Everything else of the sweep survives, and a verdict with no row is reported, not lost.
    assert got["pick"] == "A2Vid" and got["routes"]
    assert got["checked_rows_not_in_sweep"] == ["a row from an older list"]


def test_both_checks_the_list_it_just_swept_and_writes_the_joined_file(tmp_path, monkeypatch):
    """Pointing a check at some *other* list leaves nothing to join.

    Run against an older answer, every verdict lands on a name the new sweep never used:
    joining the two real runs we had matched 0 of 26 rows and reported 22 orphan verdicts.
    So `both` hands the check the answer the sweep just wrote, and writes the join itself.
    """
    from xe_forge.frontend import cli

    seen = []

    def fake_agent(step, template, context, cwd, answer, python, turns):
        seen.append((context["mode"], context["previous"], str(cwd)))
        cwd.mkdir(parents=True, exist_ok=True)
        if context["mode"] == "sweep":
            out = {"pick": "pkg.a:A", "abilities": [{"name": "pkg.a:A", "state": "absent",
                   "rank": 1, "kind": "mode", "evidence": "r.py:1"}]}  # fmt: skip
        else:
            out = {"checked": [{"name": "pkg.a:A", "verdict": "corrected", "was": "absent",
                                "is": "served at t.py:9", "cited_ok": False}]}  # fmt: skip
        (cwd / answer).write_text(json.dumps(out))
        return out

    monkeypatch.setattr(cli, "_agent", fake_agent)
    (tmp_path / "r" / "pkg").mkdir(parents=True)
    (tmp_path / "r" / "pkg" / "a.py").write_text(
        "class A:\n    def __call__(self):\n        pass\n"
    )
    rc = cli.main(["abilities", "-o", str(tmp_path / "run"), "--model", "m", "--framework", "f",
                   "--framework-python", "py", "--target", "t",
                   "--reference", str(tmp_path / "r")])  # fmt: skip
    assert rc == 0
    modes = [m for m, _, _ in seen]
    assert modes == ["sweep", "verify"], "both is two sessions, sweep first"
    # The check is handed a digest of the sweep's own answer, not the raw file and not None.
    assert seen[0][1] is None
    assert seen[1][1] and seen[1][1].endswith("previous-digest.json")
    joined = json.loads((tmp_path / "run" / "abilities.json").read_text())
    row = joined["abilities"][0]
    assert row["checked"] == "corrected" and row["was"] == "absent"
    assert row["citations_suspect"] is True
    assert joined["checked_rows_not_in_sweep"] == []


def test_an_ability_is_ported_before_the_capture_and_judged_by_withholding_its_input():
    """A capture cannot report an absent ability, so nothing reactive can trigger the patch.

    The patch round inside `capture` fires on {"unsupported": ...}. An ability is not that:
    the framework runs the model and serves another mode of it, so the capture succeeds and
    measures the wrong workload. Hence a step before the capture, and a gate that cannot be
    the usual one -- there is no path that could run this mode before the patch, so what is
    judged is that withholding the new input changes the output.
    """
    from xe_forge.claude.generator import render
    from xe_forge.frontend import cli

    ctx = {"model": "M", "framework": "FW", "python": "py", "cache": "/c", "inputs": {}, "precision": "auto",
               "quantization": "auto", "kv_cache": "auto", "refused": [], "answer": "a.json",
               "framework_notes": [], "workload": "vision", "repos": "/r", "what": "audio-to-video",
               "reason": "the reference serves it at a2vid.py:111", "batch": 1, "steps": 4, "height": 64,
               "width": 64, "frames": 1, "input_image": [], "prompt": "p", "negative_prompt": None}  # fmt: skip
    refs = {"reference": "/repos/UPSTREAM", "ability_fallback": "FallbackConditionPipeline",
                "abilities": None}  # fmt: skip
    ability = render("frontend-patch.md.j2", **ctx, missing="ability", **refs)
    # Its own arm: no native reference to name, and a gate that inverts the usual comparison.
    assert "XE_FORGE_CONDITION=0" in ability and "withheld" in ability
    assert "diffusers backend" not in ability and "custom_ops" not in ability
    assert "never that it is read correctly" in ability
    # The other two kinds keep their references, unchanged.
    assert "XE_FORGE_CONDITION" not in render("frontend-patch.md.j2", **ctx, missing="model",
                                              **refs)  # fmt: skip
    assert "XE_FORGE_CONDITION" not in render("frontend-patch.md.j2", **ctx, missing="op",
                                              **refs)  # fmt: skip
    # The reference to judge an ability against is an order, not a single answer: what runs
    # this *mode* today, then the model's own implementation, then nothing.
    for step in ("1. **the framework's own fallback**", "2. **the model's own implementation**",
                 "3. **nothing**"):  # fmt: skip
        assert step in ability, step
    assert "claim to confirm, not a fact" in ability
    assert "the number\n        that stopped it" in ability or "number that stopped it" in ability
    # The patch and its reference share one session budget, so the instruction orders them
    # rather than rationing either: several attempts at the reference are fine, last.
    assert "Leave this arm until last" in ability
    assert "Several attempts are fine" in ability
    assert "record the exact command" in ability

    # A sound file is part of what the capture is, like an input image: same resolution and
    # ordering rule, so the same clip by another path is not another workload.
    a = SimpleNamespace(workload="vision", batch=1, steps=4, height=64, width=64, frames=1,
                        input_image=[], input_audio=["./b.wav", "./a.wav"], prompt="p",
                        negative_prompt=None)  # fmt: skip
    got = cli.workload(a)
    assert got["input_audios"] == sorted(str(Path(x).resolve()) for x in ["./a.wav", "./b.wav"])
    assert cli.workload(SimpleNamespace(**{**vars(a), "input_audio": []}))["input_audios"] is None


def test_a_named_mode_the_answer_calls_served_is_captured_without_a_port(tmp_path):
    """Porting what is already there would patch a framework that needs no patch; the mode is
    named by hand, so the run goes on and captures it as it is."""
    from xe_forge.frontend import cli

    answer = tmp_path / "abilities.json"
    answer.write_text(json.dumps({"abilities": [
        {"name": "A2Vid", "state": "served"}, {"name": "Retake", "state": "absent"}]}))  # fmt: skip
    a = SimpleNamespace(ability="A2Vid", abilities=answer, model="m", framework="fw", batch=1,
                        workload="vision", steps=4, height=64, width=64, frames=1,
                        input_image=[], input_audio=[], prompt="p",
                        negative_prompt=None)  # fmt: skip
    code, python = cli.port(a, "py", tmp_path, 10, tmp_path / "repos")
    assert code == 0 and python == "py" and a.ability_served
    # And an ability the answer does not hold at all is named as such, not ported blind.
    code, _ = cli.port(SimpleNamespace(**{**vars(a), "ability": "Nope"}), "py", tmp_path, 10,
                       tmp_path / "repos")  # fmt: skip
    assert code == 1


def _wav_file(path, data, rate=48000, channels=2):
    import wave

    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())


def test_audio_is_the_third_output_kind_and_a_wrong_rate_cannot_pass(tmp_path):
    """A picture and a latent had a compare path; a waveform did not, so an audio mode could
    not be judged at all.

    Two ways a model emits audio need one threshold: a vocoded waveform is as inexact as a
    picture, while a mode that conditions on a sound file passes that file through and must
    be identical. `differing` says which happened. And a run that returns the right samples
    at the wrong rate is not a match -- that has to fail, not warn, because it is audibly a
    different sound.
    """
    import numpy as np

    from xe_forge.frontend import quality

    t = np.linspace(0, 1, 48000, endpoint=False)
    tone = np.repeat((0.4 * np.sin(2 * np.pi * 440 * t))[:, None], 2, axis=1).ravel()
    rng = np.random.default_rng(0)
    arms = {
        "same": (tone, 48000),
        "rounding": (tone + 5e-4 * rng.standard_normal(tone.size), 48000),
        "audible": (tone + 5e-2 * rng.standard_normal(tone.size), 48000),
        "half_rate": (tone, 24000),
    }
    for name, (data, rate) in arms.items():
        _wav_file(tmp_path / name / "output.wav", data, rate)

    def verdict(arm):
        a, b = [tmp_path / "same"], [tmp_path / arm]
        got = quality.quality(tmp_path, {"A": a, "B": b}, {"A": a, "B": b})
        stage = next(s for s in got["stages"] if s["stage"] == "audio")
        return stage["verdict"], (stage["b"] or [{}])[0].get("ab", {})

    assert verdict("same") == ("identical", verdict("same")[1])
    assert verdict("same")[1]["differing"] == 0.0, "a passed-through waveform is exact"
    assert verdict("rounding")[0] == "pass"
    assert verdict("audible")[0] == "fail"
    # The rate rides in the array, so disagreeing on it is tens of thousands of difference.
    rate_verdict, rate_metrics = verdict("half_rate")
    assert rate_verdict == "fail", "the right samples at the wrong rate is not a match"
    assert rate_metrics["psnr"] < 0


def test_audio_is_judged_by_its_spectrum_too_so_a_phase_shift_is_not_another_sound(tmp_path):
    """A waveform PSNR measures the samples, and one sound with another phase scores like noise
    against itself -- the SGLang A2V framework sat 15 dB from the model's own code. The log-mel
    view drops the phase: a shifted tone passes it while the waveform fails, and another tone
    fails both.
    """
    import numpy as np

    from xe_forge.frontend import quality

    t = np.linspace(0, 1, 48000, endpoint=False)

    def stereo(x):
        return np.repeat(x[:, None], 2, axis=1).ravel()

    arms = {
        "same": stereo(0.4 * np.sin(2 * np.pi * 440 * t)),
        "phase": stereo(0.4 * np.sin(2 * np.pi * 440 * t + np.pi / 2)),
        "other": stereo(0.4 * np.sin(2 * np.pi * 1760 * t)),
    }
    for name, data in arms.items():
        _wav_file(tmp_path / name / "output.wav", data)

    def verdicts(arm):
        a, b = [tmp_path / "same"], [tmp_path / arm]
        got = quality.quality(tmp_path, {"A": a, "B": b}, {"A": a, "B": b})
        return {s["stage"]: s["verdict"] for s in got["stages"] if s["stage"].startswith("audio")}

    assert verdicts("same") == {"audio": "identical", "audio_mel": "identical"}
    assert verdicts("phase") == {"audio": "fail", "audio_mel": "pass"}
    assert verdicts("other") == {"audio": "fail", "audio_mel": "fail"}


def test_two_silent_arms_do_not_pass_as_identical(tmp_path):
    """Every compare is A against B, so a port and a reference that are both silent were
    byte-identical and passed. The sound is now judged on its own as well: silence, an empty
    clip, a rate no player uses fail in the compare and in the patch check.
    """
    import numpy as np

    from xe_forge.frontend import quality
    from xe_forge.skills import patch

    for name in ("a", "b"):
        _wav_file(tmp_path / name / "output.wav", np.zeros(96000))
    got = quality.quality(tmp_path, {"A": [tmp_path / "a"], "B": [tmp_path / "b"]})
    audio = next(s for s in got["stages"] if s["stage"] == "audio")
    assert audio["verdict"] == "fail" and "silent" in audio["why"]
    assert got["verdict"] == "fail"

    record: dict = {}
    found = patch._sound_problems(tmp_path / "b", record)
    assert found and "silent" in found[0] and record["sound"]["seconds"] == 1.0
    _wav_file(tmp_path / "c" / "output.wav", 0.3 * np.ones(96000), rate=4000)
    facts = quality.audio_sanity(tmp_path / "c" / "output.wav")
    assert any("not an audio rate" in p for p in facts["problems"])
    assert facts["clipped"] == 0.0 and facts["channels"] == 2
    assert patch._sound_problems(tmp_path / "nothing", {}) == []


def test_an_ability_port_is_native_and_a_route_to_the_fallback_cannot_judge_itself():
    """The VACE port registered WanVACEPipeline in SGLang's diffusers fallback and was judged
    by that same fallback: "identical", validated, and nothing of SGLang ran (12-09). The
    writer is told to add the framework's own path; the judge, that an arm on the patch's own
    code path is no arm.
    """
    from xe_forge.claude.generator import render
    from xe_forge.frontend import cli

    a = SimpleNamespace(workload="vision", batch=1, steps=4, height=64, width=64, frames=17,
                        input_image=[], prompt="p", negative_prompt=None)  # fmt: skip
    ctx = dict(model="m", framework="fw", python="py", cache="/c", inputs={}, precision="auto",
               quantization="auto", kv_cache="auto", refused=[], answer="a.json",
               framework_notes=[], workload="vision", runtime_keys=cli.WORKLOADS["vision"],
               repos="/r", what="x", reason="y", ability=None, reference=None,
               ability_fallback="diffusers.WanVACEPipeline", abilities=None,
               missing="ability", **cli.workload(a))  # fmt: skip
    write = " ".join(render("frontend-patch.md.j2", **ctx, phase="write").split())
    assert "The patch is the framework's own path for this mode" in write
    assert "says `diffusers.WanVACEPipeline` does" in write
    assert "Registering the mode so that requests reach that fallback is not a port" in write
    judge = " ".join(render("frontend-port-validate.md.j2", **ctx, handoff="{}", repo="fw",
                            base="abc", outputs=["video"], baseline_mode=None).split())  # fmt: skip
    assert "another code path than the patch's" in judge
    assert "the patch is not native" in judge
    # An op or model patch is not told this: there the fallback is the reference by design.
    assert "own path for this mode" not in render(
        "frontend-patch.md.j2", **{**ctx, "missing": "op"}
    )


def test_every_agent_that_loads_a_model_checks_host_and_card_memory_first():
    """Out of card memory is an error the agent reads; out of host memory kills the job and the
    agent with it. Animate's checkpoint is 82 GB (an fp32 transformer) on a 96 GB node, and the
    only rule was the capture's "does it fit the device" -- while the port and judge agents
    load the model hours earlier. So all three get one check, for any model, before the first
    load: file sizes and headers against `free -g` and the card.
    """
    from xe_forge.claude.generator import render
    from xe_forge.frontend import cli

    a = SimpleNamespace(workload="vision", batch=1, steps=4, height=64, width=64, frames=1,
                        input_image=[], prompt="p", negative_prompt=None)  # fmt: skip
    ctx = dict(model="m", framework="fw", python="py", cache="/c", inputs={}, precision="auto",
               quantization="auto", kv_cache="auto", refused=[], answer="a.json",
               framework_notes=[], workload="vision", runtime_keys=cli.WORKLOADS["vision"],
               repos="/r", what="x", reason="y", ability=None, reference=None,
               ability_fallback=None, abilities=None, **cli.workload(a))  # fmt: skip
    texts = {"capture": render("frontend-capture.md.j2", **ctx),
             "judge": render("frontend-port-validate.md.j2", **ctx, missing="ability",
                             handoff="{}", repo="fw", base="abc", outputs=["video"],
                             baseline_mode=None)}  # fmt: skip
    for missing in ("op", "model", "ability"):
        texts[f"patch {missing}"] = render("frontend-patch.md.j2", **ctx, missing=missing)
    texts["port write"] = render("frontend-patch.md.j2", **ctx, missing="ability", phase="write")
    for name, text in texts.items():
        flat = " ".join(text.split())
        assert "MEMORY, BEFORE THE FIRST LOAD -- of any model" in flat, name
        assert "`free -g`" in flat and "the card's memory" in flat, name
        assert "out of host memory kills the whole job" in flat, name
        assert "loads nothing" in flat, name
    # The capture's own fit question names the host too, and is not only for large models.
    assert "the device's memory, the host's memory," in " ".join(texts["capture"].split())
    assert "running anything large" not in texts["capture"]


def test_a_mask_is_its_own_input_kind_so_masked_editing_is_chosen_by_kinds(tmp_path):
    """A mask is an image or a video file, so its suffix says nothing about its role. VACE was
    handed a control video and a mask video, both read as "video", and two modes tied --
    control-to-video and masked editing -- so the run refused and the mode was named by hand
    (12-09). With a mask kind the inputs choose the mode, and every agent is told which file
    is which.
    """
    from xe_forge.claude.generator import render
    from xe_forge.frontend import cli
    from xe_forge.frontend.abilities import select

    a = SimpleNamespace(workload="vision", batch=1, steps=4, height=64, width=64, frames=17,
                        input_image=[], input_audio=[], input_video=[], input_mask=[],
                        input_any=["ref.png", "ctrl.mp4", "mask:m.mp4"], prompt="p",
                        negative_prompt=None)  # fmt: skip
    cli.sort_inputs(a)
    assert a.input_video == ["ctrl.mp4"] and a.input_mask == ["m.mp4"]
    assert cli.input_modalities(a) == ["image", "video", "mask"]
    got = cli.workload(a)
    assert got["input_masks"] == [str(Path("m.mp4").resolve())]
    # A different mask is a different workload; the same one given another way is not.
    assert not cli._same_workload(got, {**got, "input_masks": [str(tmp_path / "o.mp4")]})
    assert cli._same_workload(got, {**got, "input_masks": 1})

    answer = {"abilities": [
        {"name": "V2V control", "kind": "mode", "state": "absent", "rank": 1,
         "inputs": ["text", "video", "image"], "required_inputs": ["video"], "outputs": ["video"]},
        {"name": "MV2V masked edit", "kind": "mode", "state": "absent", "rank": 2,
         "inputs": ["text", "video", "image", "mask"], "required_inputs": ["video", "mask"],
         "outputs": ["video"]},
    ]}  # fmt: skip
    row, why = select(answer, cli.input_modalities(a), ["video"])
    assert row and row["name"] == "MV2V masked edit", why
    # Without the mask the two still tie on kinds, as before -- the mask is what decides.
    row, why = select(answer, ["image", "video"], ["video"])
    assert row is None or row["name"] == "V2V control", why

    ctx = dict(model="m", framework="fw", python="py", cache="/c", inputs={}, precision="auto",
               quantization="auto", kv_cache="auto", refused=[], answer="a.json",
               framework_notes=[], workload="vision", runtime_keys=cli.WORKLOADS["vision"],
               repos="/r", what="x", reason="y", ability=None, reference=None,
               ability_fallback=None, abilities=None, missing="ability", phase="write", **got)  # fmt: skip
    for template in ("frontend-patch.md.j2", "frontend-port-validate.md.j2"):
        text = render(
            template,
            **{
                **ctx,
                "handoff": "{}",
                "repo": "fw",
                "base": "abc",
                "outputs": ["video"],
                "baseline_mode": None,
            },
        )
        assert f" - mask: {got['input_masks'][0]}" in text, template
        assert f" - video: {got['input_videos'][0]}" in text, template
        assert "reads **every one** of them" in text, template
    capture = render("frontend-capture.md.j2", **ctx)
    assert "mask(s): " + got["input_masks"][0] in capture and "input video(s)" in capture
    # No inputs, no block.
    bare = {**ctx, **dict.fromkeys(cli.INPUT_FIELDS)}
    assert "by kind" not in render("frontend-patch.md.j2", **bare)
    sweep = render("frontend-abilities.md.j2", mode="sweep", previous=None, model="M",
                   framework="FW", python="PY", answer="A.json", target="T", repos="R",
                   filter="fam", reference="REF", reference_repo=None)  # fmt: skip
    assert "audio, mask" in sweep.split('"inputs"')[1][:200]


def test_one_input_flag_sorts_by_kind_and_the_kind_stays_in_the_workload():
    """A flag per kind does not scale -- video and EXR are next -- but the kind must survive.

    It decides what the capture means: one file's size sets the shapes the model runs at,
    another's duration sets the frame count. So the flag is one and the recorded fields stay
    three, and a suffix nobody claims is an error rather than a guess.
    """
    from xe_forge.frontend import cli

    a = SimpleNamespace(workload="vision", batch=1, steps=4, height=64, width=64, frames=1,
                        input_image=[], input_audio=[], input_video=[],
                        input_any=["c.wav", "b.PNG", "a.mp4"], prompt="p",
                        negative_prompt=None)  # fmt: skip
    cli.sort_inputs(a)
    assert cli.input_modalities(a) == ["image", "audio", "video"]
    got = cli.workload(a)
    assert got["input_audios"] == [str(Path("c.wav").resolve())]
    assert got["input_images"] == [str(Path("b.PNG").resolve())]
    assert got["input_videos"] == [str(Path("a.mp4").resolve())]
    # The typed flags still work, and a kind nobody gave is None, so an older capture that
    # never recorded the field still matches.
    b = SimpleNamespace(**{**vars(a), "input_any": [], "input_audio": [], "input_video": []})
    assert cli.workload(b)["input_audios"] is None
    with pytest.raises(SystemExit) as exc:
        cli.sort_inputs(SimpleNamespace(**{**vars(b), "input_any": ["w.safetensors"]}))
    assert "--input-image" in str(exc.value), "it says how to answer, not just that it cannot"
    # Nothing here keeps a list of suffixes: the machine's own mime database types them,
    # down to an OpenEXR frame, and the typed flags are the way out when it cannot.
    assert cli.input_kind("f.exr") == "image"
    assert cli.input_kind("f.mkv") == "video"
    assert cli.input_kind("f.opus") == "audio"
    assert cli.input_kind("f.safetensors") is None


def test_the_ability_is_chosen_by_the_kinds_a_run_gives_and_expects():
    """Naming an ability by hand is not reproducible; the kinds are.

    A run handed a sound file and expecting video is asking for the audio-driven mode. Two
    modes taking the same kinds differ in something the kinds do not carry, so that is
    refused rather than settled by rank -- picking the higher-ranked one would quietly build
    the wrong mode.
    """
    from xe_forge.frontend.abilities import output_kinds, select

    answer = {"abilities": [
        {"name": "A2Vid", "state": "absent", "rank": 1,
         "inputs": ["text", "audio"], "outputs": ["video", "audio"]},
        {"name": "T2V", "state": "served", "inputs": ["text"], "outputs": ["video", "audio"]},
        {"name": "Retake", "state": "absent", "rank": 2,
         "inputs": ["text", "video"], "outputs": ["video", "audio"]},
        {"name": "DubIt", "state": "absent", "rank": 9,
         "inputs": ["text", "video"], "outputs": ["video", "audio"]},
    ]}  # fmt: skip
    row, why = select(answer, ["audio"], ["video"])
    assert row["name"] == "A2Vid" and "only absent mode" in why
    # A prompt is not a distinguishing kind: every mode here takes one.
    assert select(answer, [], ["video"])[0] is None
    assert "already serves" in select(answer, [], ["video"])[1]
    assert select(answer, ["video"], ["video"])[0] is None
    assert "name the one you mean" in select(answer, ["video"], ["video"])[1]
    assert select(answer, ["audio"], ["image"])[0] is None
    # Declared kinds are what the run delivers: audio alone is not served by a mode that also
    # makes a video (SGLang T2A, 12-09: "T2V already serves nothing -> audio").
    t2a = {"abilities": answer["abilities"] + [
        {"name": "T2A", "state": "absent", "inputs": ["text"], "required_inputs": ["text"],
         "outputs": ["audio"]}]}  # fmt: skip
    assert "already serves" in select(t2a, [], ["audio"])[1], "derived: at least"
    row, why = select(t2a, [], ["audio"], exact_outputs=True)
    assert row["name"] == "T2A", why
    assert select(t2a, ["audio"], ["video", "audio"], exact_outputs=True)[0]["name"] == "A2Vid"
    assert select(t2a, ["audio"], ["video"], exact_outputs=True)[0] is None
    # The picture side is derived from the frame count; sound has to be declared.
    assert output_kinds(SimpleNamespace(workload="vision", frames=1)) == ["image"]
    assert output_kinds(SimpleNamespace(workload="vision", frames=97)) == ["video"]
    both = SimpleNamespace(workload="vision", frames=97, output_kind=["video", "audio"])
    assert output_kinds(both) == ["video", "audio"]


def test_a_patch_nothing_could_judge_says_why_and_is_not_recorded_as_passing(tmp_path):
    """An ability whose reference cannot run here is still worth having -- quietly is not.

    The model's own implementation is often too large for the card, or wants weights nobody
    published. The flow has to continue, so the one thing that must not happen is a record
    that reads like a checked one: `reference` carries the number that stopped it and
    `validated` is false.
    """
    from xe_forge.skills.patch import _unvalidated

    args = SimpleNamespace(reference_unavailable="needs 114 GB; the card has 32")
    got = _unvalidated(args, {"patched_s": 12.0}, "--no-reference")
    assert got["validated"] is False
    assert "114 GB" in got["reference"] and got["reference"].startswith("not run")
    assert "absent" in got["timing"], "no pair, no timing figure"
    # Without a reason it still cannot claim a verdict, and it does not pretend to one.
    bare = _unvalidated(SimpleNamespace(), {}, "--no-reference")
    assert bare["validated"] is False and bare["reference"] == "not run (--no-reference)"


def test_the_sweep_is_cached_on_the_two_trees_not_on_the_run(tmp_path, monkeypatch):
    """A vision run sweeps before it measures, and must not pay for it every time.

    What the framework serves of a model is not something a capture can discover: it captures
    whatever it can ask for and passes. So the sweep runs first -- but it reads two trees
    rather than a device, so its answer holds while those trees do. The key carries their
    commits, so a pull invalidates it instead of silently keeping it.
    """
    import subprocess

    from xe_forge.frontend.abilities import cache_path

    for name in ("target", "reference"):
        d = tmp_path / name
        d.mkdir()
        subprocess.run(["git", "-C", str(d), "init", "-q"], check=True)
        (d / "f.py").write_text("x = 1\n")
        subprocess.run(["git", "-C", str(d), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(d), "-c", "user.email=a@b", "-c", "user.name=a",
                        "commit", "-qm", "one"], check=True)  # fmt: skip

    key = {"model": "M", "framework": "FW", "target": str(tmp_path / "target"),
               "reference": str(tmp_path / "reference")}  # fmt: skip
    first = cache_path(tmp_path / "cache", **key)
    assert first == cache_path(tmp_path / "cache", **key), "the same trees, the same answer"
    # Another framework reads the same model differently, so it is another answer.
    assert first != cache_path(tmp_path / "cache", **{**key, "framework": "OTHER"})
    # A commit in either tree invalidates it: the answer was a reading of that code.
    (tmp_path / "target" / "f.py").write_text("x = 2\n")
    subprocess.run(["git", "-C", str(tmp_path / "target"), "-c", "user.email=a@b",
                    "-c", "user.name=a", "commit", "-aqm", "two"], check=True)  # fmt: skip
    assert first != cache_path(tmp_path / "cache", **key)


def test_the_sweep_reads_the_fallback_as_a_source_of_abilities_not_only_a_check():
    """A mode the fallback has and the reference lacks is invisible if only one side is read.

    The library a framework falls back to can expose a mode the model's own repository never
    wrapped as an entry point -- a step it runs only inside a larger pipeline. Nothing in the
    target can be asked for it, so it is missing; and it is the cheapest kind to add, because
    what judges the port is already installed. Reading the reference alone drops it.
    """
    from xe_forge.claude.generator import render

    text = render("frontend-abilities.md.j2", mode="sweep", previous=None, model="M",
                  framework="FW", python="PY", answer="A.json", target="T", reference="R",
                  reference_repo=None, repos="REPOS", filter="fam")  # fmt: skip
    assert "- **Fallback**" in text
    assert "Two sources of abilities, not one" in text
    assert "a row in its own right" in text
    # Every row says which side it came from, or the two cannot be told apart later.
    assert '"found_in": "reference" | "fallback" | "both"' in text
    # Completeness is over both sides, not the reference alone.
    assert "every one of the fallback's" in text


def test_the_sweep_may_not_cite_notes_written_about_the_trees():
    """A real run went and read this workspace's own notes on the very question it was asked.

    Those notes hold conclusions from an earlier pass, and an earlier pass's citations were
    found unsound in a fifth of its rows. Quoting them back launders a mistake into a fresh
    answer with a line number attached, and nothing downstream can tell the difference. The
    trees are the only evidence; notes are at most a hint about where to look.
    """
    from xe_forge.claude.generator import render

    text = render("frontend-abilities.md.j2", mode="sweep", previous=None, model="M",
                  framework="FW", python="PY", answer="A.json", target="T", reference="R",
                  reference_repo=None, repos="REPOS", filter="")  # fmt: skip
    assert "notes,\n   memories, a design document, an earlier answer" in text
    assert "cite only what you then read yourself" in text


def test_a_vision_run_with_a_target_sweeps_before_it_ports(tmp_path, monkeypatch):
    """This branch held two NameErrors in a row, and no test had ever executed it.

    Its import lived in another function (`CACHE is not defined`), and it read an argument
    the run parser did not declare (`reference_repo`). Both died after slurm had allocated a
    node and checked 73 GB of weights, which is the most expensive place to learn of a typo.
    It is reached only with a vision workload, a target and no answer -- which is why
    stubbing an agent and calling port() never touched it.
    """
    from xe_forge.frontend import cli

    seen = []

    def fake_main(argv):
        seen.append(argv)
        out = Path(argv[argv.index("-o") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "abilities.json").write_text(json.dumps({"abilities": [
            {"name": "up.scale:Upscale", "state": "absent", "rank": 1, "kind": "scale",
             "inputs": ["video"], "outputs": ["video"], "found_in": "fallback"}]}))  # fmt: skip
        return 0

    (tmp_path / "tree" / "up").mkdir(parents=True)
    (tmp_path / "tree" / "up" / "scale.py").write_text(
        "class Upscale:\n    def __call__(self, video):\n        pass\n"
    )

    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.setattr(cli, "CACHE", tmp_path / "cache")
    a = SimpleNamespace(workload="vision", model="M", framework="FW", framework_python="py",
                        target=str(tmp_path / "tree"), abilities=None)  # fmt: skip
    # No reference and no reference_repo attribute at all: the run parser once lacked it, and
    # the branch must not depend on an attribute's presence.
    assert cli.swept_abilities(a, tmp_path / "run", 10) == 0
    assert seen and "--target" in seen[0] and "--reference" not in seen[0]
    assert a.abilities and Path(a.abilities).is_file()
    # Second time it is cached, so no sweep runs and the answer is the same file.
    seen.clear()
    b = SimpleNamespace(**{**vars(a), "abilities": None})
    assert cli.swept_abilities(b, tmp_path / "run", 10) == 0
    assert not seen and b.abilities == a.abilities
    # And the kinds alone pick the row the sweep wrote -- no name typed by hand.
    from xe_forge.frontend.abilities import select

    row, why = select(json.loads(Path(a.abilities).read_text()), ["video"], ["video"])
    assert row["name"] == "up.scale:Upscale", why
    # A cached answer from before the naming rule is swept again, not used.
    cached = Path(a.abilities)
    cached.write_text(json.dumps({"abilities": [
        {"name": "Upscale a video", "state": "absent", "kind": "scale"}]}))  # fmt: skip
    c = SimpleNamespace(**{**vars(a), "abilities": None})
    seen.clear()
    assert cli.swept_abilities(c, tmp_path / "run", 10) == 0
    assert seen and cached.with_suffix(".unnamed.json").is_file()


def test_the_run_declares_every_argument_its_ability_path_reads():
    """The second failure was an argument the sweep read and the parser never declared.

    Reading it with getattr would have hidden the mistake instead of fixing it: a reference
    repository passed to the sweep but not accepted by the run is a silently narrower answer.
    """
    import contextlib
    import io

    from xe_forge.frontend.cli import main

    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(SystemExit):
        main(["run", "--help"])
    helptext = out.getvalue()
    for flag in ("--target", "--reference", "--reference-repo", "--mode", "--abilities",
                 "--input", "--output-kind"):  # fmt: skip
        assert flag in helptext, flag
    assert "--ability " not in helptext and "--ability," not in helptext  # one name: --mode


def test_port_builds_its_agent_context_and_hands_on_a_patched_stack(tmp_path, monkeypatch):
    """The same undefined name killed two jobs in two functions, minutes of node time apart.

    `CACHE` was imported inside two of the three functions that use it, and the third built
    its agent context without it. A test that stops at the argument parsing cannot catch
    that: the line only runs once an ability has been chosen. So this one drives port() to
    the end -- context, gate, stack.json -- with the agent and the gate stubbed.
    """
    from xe_forge.frontend import cli

    work = tmp_path / "run" / "port"
    answer = tmp_path / "abilities.json"
    answer.write_text(json.dumps({"abilities": [
        {"name": "Upscale a video", "state": "absent", "inputs": ["video"],
         "outputs": ["video"], "reference": "up.py:1", "needs_weights": "none",
         "target_seams": ["t.py:9"], "fallback_serves": "FallbackUpscale",
         "citations_suspect": True}]}))  # fmt: skip

    contexts = []

    def fake_agent(step, template, context, cwd, ans, python, turns):
        contexts.append(context)
        cwd.mkdir(parents=True, exist_ok=True)
        (cwd / ans).write_text(json.dumps({"notes": "done"}))
        (cwd / "patch.json").write_text(json.dumps({"python": "/patched/python"}))
        return {"notes": "done"}

    monkeypatch.setattr(cli, "_agent", fake_agent)
    monkeypatch.setattr(cli, "_tool", lambda *a, **k: 0)
    a = SimpleNamespace(ability="Upscale a video", abilities=answer, model="M", framework="FW",
                        workload="vision", batch=1, steps=4, height=64, width=64, frames=1,
                        input_image=[], input_audio=[], input_video=["clip.mp4"], prompt="p",
                        negative_prompt=None, inputs={}, precision="auto",
                        quantization="auto", kv_cache="auto", framework_note=[])  # fmt: skip
    code, python = cli.port(a, "py", tmp_path / "run", 10, tmp_path / "repos")
    assert code == 0 and python == "/patched/python"
    ctx = contexts[0]
    assert ctx["cache"] == cli.CACHE, "the context carries the cache the agents read"
    assert ctx["missing"] == "ability" and ctx["what"] == "Upscale a video"
    # The row's own findings reach the agent, including the warning not to trust its lines.
    assert "up.py:1" in ctx["reason"] and "t.py:9" in ctx["reason"]
    assert "trust none of them unread" in ctx["reason"]
    assert ctx["ability_fallback"] == "FallbackUpscale"
    # And the capture that follows continues on the patched interpreter.
    stack = json.loads((tmp_path / "run" / "stack.json").read_text())
    assert stack["python"] == "/patched/python" and str(work) in stack["patches"]


def test_an_input_is_the_same_work_whether_recorded_as_a_path_or_a_count():
    """The first video-input capture recorded `input_videos: 1` against a request of paths.

    It was refused after parsing at 99.6% attribution, which is the worst way to lose a
    capture: the work was right and only the bookkeeping disagreed. A launcher recording a
    count is not wrong -- the count is what identifies how much work there was -- so paths
    are compared when both sides have them and counts when either side knows only that.
    """
    from xe_forge.frontend.cli import _same_workload

    want = {"input_videos": ["/a/clip.mp4"], "input_images": None, "input_audios": None}
    assert _same_workload(want, {"input_videos": 1, "input_images": 0, "input_audios": 0})
    # But a count still carries information: two clips is not one, and one is not none.
    assert not _same_workload({"input_videos": ["/a.mp4", "/b.mp4"]}, {"input_videos": 1})
    assert not _same_workload({"input_videos": ["/a.mp4"]}, {"input_videos": 0})
    # With paths on both sides the path decides, and a launcher's extra description does not.
    assert _same_workload({"input_videos": ["/a.mp4"]},
                          {"input_videos": [{"path": "/a.mp4", "size": [2, 2]}]})  # fmt: skip
    assert not _same_workload({"input_videos": ["/a.mp4"]}, {"input_videos": ["/b.mp4"]})


def test_the_capture_prompt_says_a_reason_goes_in_notes_not_in_a_compared_field():
    """A capture recorded quantization as a sentence explaining why fp8 did not apply.

    It was true -- the mode loads no transformer to quantize -- and it refused the capture,
    because that field is compared against the request verbatim. The explanation belongs
    where it is read rather than compared.
    """
    from xe_forge.claude.generator import render
    from xe_forge.frontend import cli

    a = SimpleNamespace(workload="vision", batch=1, steps=4, height=64, width=64, frames=1,
                        input_image=[], input_audio=[], input_video=[], prompt="p",
                        negative_prompt=None)  # fmt: skip
    text = render("frontend-capture.md.j2", model="m", framework="fw", python="py", cache="/c",
                  inputs={}, precision="auto", quantization="fp8", kv_cache="auto",
                  refused=[], answer="a.json", framework_notes=[], workload="vision",
                  runtime_keys=cli.WORKLOADS["vision"], ability=None,
                  **cli.workload(a))  # fmt: skip
    assert "a sentence put in\n   one of them refuses the capture it describes" in text
    assert 'the reason goes in "notes", where it is read and\n   not compared' in text


def test_a_capture_with_no_gemm_is_judged_on_the_weights_it_does_carry():
    """A convolutional mode has no GEMM, and the precision check refused it for that.

    LTX's standalone latent upsample is a VAE encode, an upsampler and a VAE decode: 355
    conv3d calls, zero matmuls. `w_bytes` comes only from an op with a `gemm` spec, so it
    was None and the named parse always refused -- after the capture had parsed at 99.6%.
    Declaring a conv as a GEMM to satisfy it would have been false: `_one_gemm` reads K from
    the activation's last dimension, which for a conv is the width, not Cin*kD*kH*kW.
    """
    from xe_forge.frontend import ir
    from xe_forge.skills.capture import _precision_problems

    def conv(weight_dtype):
        return ir.CapturedOp(
            id="c", framework_op="aten::conv3d",
            args=[ir.TensorArg([1, 512, 5, 64, 96], "bfloat16"),
                  ir.TensorArg([512, 512, 3, 3, 3], weight_dtype)],
            scalars=[None, None], kernel_symbols={"conv": 1.0}, calls=1, device_us=1.0,
            framework_meta={"arg_names": ["input", "weight"]},
        )  # fmt: skip

    run = {"runtime": {"precision": "bfloat16", "quantization": "unquantized:bfloat16"},
           "precision": {"compute": "bfloat16", "dtypes": {"bfloat16": 1.0},
                         "w_bytes": None}}  # fmt: skip
    # The weights are there, in the declared dtype: nothing to complain about.
    assert _precision_problems(run, named=True, ops=[conv("bfloat16")]) == []
    # A declaration no weight supports is still caught -- that is what the check is for.
    said = _precision_problems(run, named=True, ops=[conv("float16")])
    assert said and "no node reads what was declared" in said[0]
    # And a trace carrying no weight at all cannot support any declaration.
    bare = ir.CapturedOp(id="e", framework_op="aten::silu",
                         args=[ir.TensorArg([8], "bfloat16")], scalars=[None],
                         kernel_symbols={"silu": 1.0}, calls=1, device_us=1.0)  # fmt: skip
    said = _precision_problems(run, named=True, ops=[bare])
    assert said and "no weight was captured at all" in said[0]


def test_a_port_is_written_by_one_session_and_judged_by_a_second_that_starts_small(
    tmp_path, monkeypatch
):
    """The LTX-2.5 A2V port judged its patch at the end of the session that wrote it, at
    315k-456k tokens of context re-read on every step: about half of its $18.91. So the
    writer stops once the patch runs, and hands a short summary to a validator that wires the
    reference arm and runs the check -- and each half keeps its own log."""
    from xe_forge.claude.generator import render
    from xe_forge.frontend import cli

    answer = tmp_path / "abilities.json"
    answer.write_text(json.dumps({"abilities": [
        {"name": "Audio to video", "state": "absent", "inputs": ["audio"],
         "outputs": ["video", "audio"], "reference": "a2vid.py:111"}]}))  # fmt: skip
    calls = []

    def fake_agent(step, template, context, cwd, ans, python, turns):
        calls.append((step, template, context.get("phase"), ans))
        cwd.mkdir(parents=True, exist_ok=True)
        (cwd / "session.log").write_text(f"{step} log\n")
        (cwd / "prompt.md").write_text(f"{step} prompt\n")
        if step == "port":
            (cwd / "patch.json").write_text(json.dumps(
                {"python": "/patched/python", "repo": "fw-a2v", "base": "abc123"}))  # fmt: skip
            got = {"phase": "write", "notes": "adds A2V",
                   "handoff": {"seams": ["mel front end follows audio_vae/ops.py:11"]}}  # fmt: skip
        else:
            assert "mel front end follows audio_vae/ops.py:11" in context["handoff"]
            assert context["repo"] == "fw-a2v" and context["base"] == "abc123"
            got = {"notes": "judged by the official pipeline"}
        (cwd / ans).write_text(json.dumps(got))
        return got

    checks = []
    monkeypatch.setattr(cli, "_agent", fake_agent)
    monkeypatch.setattr(cli, "_tool", lambda py, *argv, **env: checks.append(argv) or 0)
    a = SimpleNamespace(ability=None, abilities=answer, model="M", framework="FW",
                        workload="vision", batch=1, steps=4, height=64, width=64, frames=17,
                        input_image=[], input_audio=["clip.wav"], input_video=[],
                        output_kind=["video", "audio"], prompt="p", negative_prompt=None,
                        inputs={}, precision="auto", quantization="auto", kv_cache="auto",
                        framework_note=[])  # fmt: skip
    run = tmp_path / "run"
    # No mode named: the run lists what fits and stops; it never chooses one itself.
    code, python = cli.port(a, "py", run, 10, tmp_path / "repos")
    assert code == 2 and not calls
    assert "Audio to video [absent]" in (run / "modes.txt").read_text()
    a.ability = "Audio to video"
    code, python = cli.port(a, "py", run, 10, tmp_path / "repos")
    assert code == 0 and python == "/patched/python"
    assert [c[:3] for c in calls] == [
        ("port", "frontend-patch.md.j2", "write"),
        ("port-validate", "frontend-port-validate.md.j2", None),
    ]
    # The condition gate still runs after both halves.
    assert checks and checks[0][:2] == ("patch", "check") and "ability" in checks[0]
    work = run / "port"
    assert (work / "session-write.log").read_text() == "port log\n"
    assert (work / "session.log").read_text() == "port-validate log\n"
    assert (work / "prompt-write.md").is_file()

    # A run stopped after the writer resumes at the validator, not at a second patch.
    (work / "validated.json").unlink()
    (run / "stack.json").unlink()
    calls.clear()
    code, _ = cli.port(SimpleNamespace(**vars(a)), "py", run, 10, tmp_path / "repos")
    assert code == 0 and [c[0] for c in calls] == ["port-validate"]
    # And one fully done is not redone.
    calls.clear()
    assert cli.port(a, "py", run, 10, tmp_path / "repos")[0] == 0 and not calls

    # The writer's prompt holds no reference arm and no check; the validator's holds both.
    ctx = {"framework": "FW", "model": "M", "what": "A2V", "reason": "r", "python": "py",
           "repos": "/r", "workload": "vision", "prompt": "p", "negative_prompt": None,
           "frames": 17, "abilities": None, "reference": "/ref", "ability_fallback": None,
           "batch": 1, "inputs": {}, "precision": "auto", "missing": "ability"}  # fmt: skip
    write = render("frontend-patch.md.j2", **ctx, phase="write", answer="patched.json")
    assert "XE_FORGE_CONDITION=0" in write and "handoff" in write
    assert "xe-forge-skill patch check ." not in write and "3. **nothing**" not in write
    judge = render("frontend-port-validate.md.j2", **ctx, answer="validated.json",
                   handoff="{}", repo="fw-a2v", base="abc",
                   outputs=["video", "audio"], baseline_mode="LTX2TwoStagePipeline")  # fmt: skip
    # The baseline: generate.sh offers the served mode, and the check is told which one.
    assert "XE_FORGE_BASELINE=1" in judge and '--baseline-mode "LTX2TwoStagePipeline"' in judge
    assert "never under the patch" in judge
    # The validator runs the check exactly as port() will, so the later call cannot record
    # less than it did; and it names its arm, so the record can.
    assert "--missing ability --outputs video audio" in judge
    assert "--reference-arm" in judge and '"reference_arm"' in judge
    for must in ("XE_FORGE_NATIVE=1", "3. **nothing**", "reference_unavailable",
                 "xe-forge-skill patch check .", "fix it in /r/fw-a2v"):  # fmt: skip
        assert must in judge, must


def test_a_mode_matches_when_it_requires_what_was_given_and_accepts_the_rest():
    """The first clean end-to-end run stopped at the mode choice, handed only a sound file.

    Audio-to-video lists {text, audio, image}: it also accepts a first-frame image. Exact
    equality matched nothing. Superset matching would match too much -- re-dubbing and
    retaking accept audio as well, and require a video. So a row says what it requires, and
    the match that requires most of what was given wins: a chunking option accepts a sound
    because the mode it modifies does, and is not what a run asks for.
    """
    from xe_forge.frontend.abilities import select

    answer = {"abilities": [
        {"name": "A2Vid", "state": "absent", "kind": "mode", "inputs": ["text", "audio", "image"],
         "required_inputs": ["audio"], "outputs": ["video", "audio"]},
        {"name": "Retake", "state": "absent", "kind": "mode", "inputs": ["video", "audio", "text"],
         "required_inputs": ["video"], "outputs": ["video", "audio"]},
        {"name": "DubIt", "state": "absent", "kind": "mode", "inputs": ["text", "video", "audio"],
         "required_inputs": ["video"], "outputs": ["video", "audio"]},
        {"name": "chunked", "state": "absent", "kind": "scale", "inputs": ["text", "image", "audio"],
         "required_inputs": [], "outputs": ["video", "audio"]},
        {"name": "T2V", "state": "served", "kind": "mode", "inputs": ["text", "image"],
         "required_inputs": [], "outputs": ["video", "audio"]},
    ]}  # fmt: skip
    for given in (["audio"], ["audio", "image"]):
        row, why = select(answer, given, ["video", "audio"])
        assert row and row["name"] == "A2Vid", why
    # Two modes require a video and accept audio: refused, not settled by rank.
    row, why = select(answer, ["video", "audio"], ["video", "audio"])
    assert row is None and "name the one you mean" in why
    # Nothing handed in is the plain mode, which is already served.
    row, why = select(answer, [], ["video"])
    assert row is None and "already serves" in why
    # A row that does not say what it requires is read exactly, and the reason says why.
    bare = {"abilities": [{**r, "required_inputs": None} for r in answer["abilities"]]}
    bare["abilities"] = [{k: v for k, v in r.items() if v is not None} for r in bare["abilities"]]
    row, why = select(bare, ["audio"], ["video", "audio"])
    assert row is None and "required_inputs" in why


def test_u5_the_mode_that_requires_an_input_wins_for_every_input_kind():
    """U5: a mode that *needs* what was handed in beats one that only *accepts* it.

    The rule was first proven with audio only, because audio is what broke the clean run.
    The same rule must hold for an image and for a video, or a run handed a still or a clip
    picks an option of the plain mode instead of the mode it asked for.
    """
    from xe_forge.frontend.abilities import select

    def row(name, inputs, required, outputs, state="absent", kind="mode"):
        return {"name": name, "state": state, "kind": kind, "inputs": ["text", *inputs],
                "required_inputs": required, "outputs": outputs}  # fmt: skip

    answer = {"abilities": [
        # accepts an image and a video, requires neither: an option of the plain mode
        row("chunked long output", ["image", "video", "audio"], [], ["video"], kind="scale"),
        # requires an image: it is what a run handing in a still asks for
        row("keyframe interpolation", ["image"], ["image"], ["video"], kind="conditioning"),
        # requires a video: what a run handing in a clip asks for
        row("upscale a clip", ["video"], ["video"], ["video"], kind="scale"),
        # served plain mode: takes an optional image, requires nothing
        row("text/image to video", ["image"], [], ["video"], state="served"),
    ]}  # fmt: skip

    # A still, and a served mode accepts one: nothing to port. Keyframes also require a
    # still, but porting them would build what the run did not need; naming it overrides.
    got, why = select(answer, ["image"], ["video"])
    assert got is None and "already serves" in why, why
    # The same still, where nothing served accepts an image: the mode that requires it.
    unserved = {"abilities": [r for r in answer["abilities"] if r["state"] != "served"]}
    got, why = select(unserved, ["image"], ["video"])
    assert got and got["name"] == "keyframe interpolation", why
    # A clip: the mode that requires one, not the option that only accepts it.
    got, why = select(answer, ["video"], ["video"])
    assert got and got["name"] == "upscale a clip", why
    # Nothing handed in: the served plain mode, not the option that accepts everything.
    got, why = select(answer, [], ["video"])
    assert got is None and "already serves" in why, why
    # A still and a clip: no mode takes both, and the option that accepts everything but
    # requires nothing must not be picked -- it was, before this test.
    got, why = select(answer, ["image", "video"], ["video"])
    assert got is None and "no ability takes" in why, why


def test_u6_a_port_nothing_could_judge_still_hands_the_capture_a_stack(tmp_path, monkeypatch):
    """U6: an unjudged port is recorded as such, and the run goes on to capture.

    The record half was tested; the flow half was not. A port whose reference cannot run on
    the card is still worth having, so the reason must reach `patch check` as
    --reference-unavailable, and port() must still write stack.json for the capture.
    """
    from xe_forge.frontend import cli

    answer = tmp_path / "abilities.json"
    answer.write_text(json.dumps({"abilities": [
        {"name": "Big mode", "state": "absent", "kind": "mode", "inputs": ["audio"],
         "required_inputs": ["audio"], "outputs": ["video"]}]}))  # fmt: skip

    def fake_agent(step, template, context, cwd, ans, python, turns):
        cwd.mkdir(parents=True, exist_ok=True)
        if ans == "patched.json":
            got = {"phase": "write", "handoff": {"note": "written"}}
        else:
            got = {"reference_unavailable": "needs 114 GiB; the card has 32"}
        (cwd / ans).write_text(json.dumps(got))
        (cwd / "patch.json").write_text(json.dumps({"python": "/patched/python"}))
        return got

    tool_calls = []
    monkeypatch.setattr(cli, "_agent", fake_agent)
    monkeypatch.setattr(cli, "_tool", lambda *a, **k: tool_calls.append(a) or 0)
    a = SimpleNamespace(ability="Big mode", abilities=answer, model="M", framework="FW",
                        workload="vision", batch=1, steps=4, height=64, width=64, frames=1,
                        input_image=[], input_audio=["a.wav"], input_video=[], prompt="p",
                        negative_prompt=None, inputs={}, precision="auto",
                        quantization="auto", kv_cache="auto", framework_note=[])  # fmt: skip
    code, python = cli.port(a, "py", tmp_path / "run", 10, tmp_path / "repos")
    assert code == 0 and python == "/patched/python"
    check = [list(c) for c in tool_calls if "check" in c]
    assert check, "patch check must still run"
    argv = check[0]
    assert "--reference-unavailable" in argv
    assert argv[argv.index("--reference-unavailable") + 1] == "needs 114 GiB; the card has 32"
    stack = json.loads((tmp_path / "run" / "stack.json").read_text())
    assert stack["python"] == "/patched/python", "the capture continues on the patched stack"


def _fake_generate(work: Path, *, reuse: bool, cond_changes: bool = True, audio: bool = True):
    """A generate.sh that writes the artifacts a vision check reads, with numpy, in seconds.

    The patched run writes a latent and frames; XE_FORGE_CONDITION=0 writes the same with a
    different latent (the input is read) unless ``cond_changes`` is false; XE_FORGE_NATIVE=1
    writes the patched run's artifacts exactly (the reference agrees). With ``reuse`` it also
    writes the withheld run into XE_FORGE_CONDITION_OUT from the same process, and counts its
    own invocations so the test can see whether a second load happened.
    """
    script = work / "gen.py"
    script.write_text(f"""
import os, sys, wave
import numpy as np
from pathlib import Path
calls = Path(sys.argv[1]) / "calls"
calls.write_text(str(int(calls.read_text()) + 1) if calls.exists() else "1")

def write(out, cond=True):
    out = Path(out); (out / "frames").mkdir(parents=True, exist_ok=True)
    lat = np.full((4, 8), 1.0 if cond or not {cond_changes} else 2.0, dtype=np.float32)
    np.save(out / "latent_step1.npy", lat); np.save(out / "latent_final.npy", lat)
    np.save(out / "frames" / "f0000.npy", np.zeros((8, 8, 3), np.float32) + lat.mean())
    if {audio}:
        with wave.open(str(out / "output.wav"), "wb") as f:
            f.setnchannels(2); f.setsampwidth(2); f.setframerate(48000)
            t = np.arange(12000) / 48000  # 0.25 s of a quiet tone: silence fails on its own
            f.writeframes(np.repeat(3000 * np.sin(2 * np.pi * 440 * t), 2).astype("<i2").tobytes())

out = os.environ["OUT"]
cond = os.environ.get("XE_FORGE_CONDITION", "1") != "0"
write(out, cond)
if {reuse} and os.environ.get("XE_FORGE_CONDITION_OUT"):
    write(os.environ["XE_FORGE_CONDITION_OUT"], cond=False)
""")
    (work / "generate.sh").write_text(f'exec "$FRAMEWORK_PYTHON" {script} {work}\n')


def _ability_args(work, **kw):
    base = {
        "dir": str(work),
        "missing": "ability",
        "outputs": ["video", "audio"],
        "reference_arm": None,
        "reference_unavailable": None,
        "no_reference": False,
    }
    return SimpleNamespace(**{**base, **kw})


def test_the_withheld_run_reuses_the_loaded_model_when_generate_sh_offers_it(tmp_path):
    """Loading the model is most of a short check run: the second A2V load was 127 s and 220 s.

    A generate.sh that honours XE_FORGE_CONDITION_OUT writes both runs from one process, and
    the check must then not start a second one. One that does not still gets the old,
    separate XE_FORGE_CONDITION=0 run.
    """
    import sys as _sys

    from xe_forge.skills import patch

    for reuse, calls_expected, how in ((True, 1, "same process"), (False, 2, "a separate run")):
        work = tmp_path / f"reuse-{reuse}"
        work.mkdir()
        _fake_generate(work, reuse=reuse)
        out, cond = work / "out", work / "cond"
        out.mkdir()
        cond.mkdir()
        env = {**patch._env(), "FRAMEWORK_PYTHON": _sys.executable, "OUT": str(out),
               "XE_FORGE_CONDITION_OUT": str(cond)}  # fmt: skip
        subprocess.run(["bash", str(work / "generate.sh")], cwd=work, env=env, check=True)
        record: dict = {}
        found = patch._ability(_ability_args(work), work, _sys.executable, out, cond, record)
        assert found == [], found
        assert int((work / "calls").read_text()) == calls_expected
        assert record["conditioning"]["withheld"].startswith(how)


def test_both_checks_are_recorded_and_an_asked_for_output_must_exist(tmp_path):
    """The strong check was run and then erased by a second, weak-only check.

    Now one check records both, each under its own name; and a port asked for sound that
    writes only frames fails, instead of passing every comparison that skipped the stage.
    """
    import sys as _sys

    from xe_forge.skills import patch

    def run(work, **kw):
        out, cond = work / "out", work / "cond"
        out.mkdir()
        cond.mkdir()
        env = {**patch._env(), "FRAMEWORK_PYTHON": _sys.executable, "OUT": str(out),
               "XE_FORGE_CONDITION_OUT": str(cond)}  # fmt: skip
        subprocess.run(["bash", str(work / "generate.sh")], cwd=work, env=env, check=True)
        record: dict = {}
        found = patch._ability(_ability_args(work, **kw), work, _sys.executable, out, cond,
                               record)  # fmt: skip
        return found, record

    work = tmp_path / "both"
    work.mkdir()
    _fake_generate(work, reuse=True)
    found, record = run(work, reference_arm="the official A2Vid at abc123")
    assert found == [], found
    assert record["official"]["arm"] == "the official A2Vid at abc123"
    assert record["official"]["verdict"] in ("pass", "identical")
    assert record["conditioning"]["verdict"] not in ("pass", "identical"), "the input is read"
    assert record["validated"] is True
    assert "official A2Vid" in record["reference"] and "withheld" in record["reference"]

    # No arm: the weak check alone, and the record does not claim a strong one.
    work = tmp_path / "weak"
    work.mkdir()
    _fake_generate(work, reuse=True)
    found, record = run(work)
    assert found == [] and "official" not in record

    # Asked for audio, wrote none: a failure, named.
    work = tmp_path / "silent"
    work.mkdir()
    _fake_generate(work, reuse=True, audio=False)
    found, record = run(work)
    assert record["outputs"]["missing"] == ["audio"]
    assert any("wrote no audio" in p for p in found), found

    # The input changes nothing: the weak check fails, whatever else holds.
    work = tmp_path / "ignored"
    work.mkdir()
    _fake_generate(work, reuse=True, cond_changes=False)
    found, record = run(work)
    assert any("changed nothing" in p for p in found), found


def _fake_baseline_generate(
    work: Path, *, port_gap: float, framework_gap: float, honours_baseline: bool = True
) -> None:
    """A generate.sh whose distance from the reference is set by the test.

    No flag: the port, ``port_gap`` from the reference. XE_FORGE_NATIVE=1: the reference.
    XE_FORGE_BASELINE=1: the framework before the port running the served mode,
    ``framework_gap`` from the reference; with NATIVE too, the reference of that mode.
    XE_FORGE_CONDITION=0: far from everything (the input is read). It logs which Python
    each run was started with, so the test can see the baseline used the pre-port stack.
    """
    script = work / "gen.py"
    script.write_text(f"""
import os
import numpy as np
from pathlib import Path
out = Path(os.environ["OUT"]); (out / "frames").mkdir(parents=True, exist_ok=True)
native = os.environ.get("XE_FORGE_NATIVE") == "1"
base = os.environ.get("XE_FORGE_BASELINE") == "1"
cond = os.environ.get("XE_FORGE_CONDITION", "1") != "0"
if base and not {honours_baseline}:
    raise SystemExit("XE_FORGE_BASELINE is not implemented")
with open(Path("{work}") / "pythons.log", "a") as f:
    f.write(("baseline " if base else "") + ("native " if native else "") + os.environ["FRAMEWORK_PYTHON"] + "\\n")
gap = 0.0 if native else ({framework_gap} if base else {port_gap})
value = 1.0 + gap if cond else 5.0
lat = np.full((4, 8), value, dtype=np.float32)
for n in ("latent_step1.npy", "latent_final.npy"):
    np.save(out / n, lat)
np.save(out / "frames" / "f0000.npy", np.full((8, 8, 3), value / 10, np.float32))
""")
    (work / "generate.sh").write_text(f'exec "$FRAMEWORK_PYTHON" {script}\n')


def test_the_port_is_judged_against_how_far_the_framework_already_was(tmp_path):
    """The strong check alone cannot tell a port defect from a gap the framework already had.

    LTX-2.5's stage 2 sits 0.099 off the official step with or without the audio-to-video
    port; the agent's own control ran the *patched* pipeline with the sound off, which
    measures the patch against itself. So the check runs the served mode under the framework
    as it was before the port, and the reference on that mode, and holds the port to that.
    """
    import sys as _sys

    from xe_forge.skills import patch

    pre = tmp_path / "pre_python"
    pre.write_text(f'#!/bin/bash\nexec {_sys.executable} "$@"\n')
    pre.chmod(0o755)

    def run(name, **kw):
        work = tmp_path / name
        work.mkdir()
        honours = kw.pop("honours_baseline", True)
        mode = kw.pop("mode", "plain text-to-video")
        _fake_baseline_generate(work, honours_baseline=honours, **kw)
        out, cond = work / "out", work / "cond"
        out.mkdir()
        cond.mkdir()
        env = {**patch._env(), "FRAMEWORK_PYTHON": _sys.executable, "OUT": str(out)}
        subprocess.run(["bash", str(work / "generate.sh")], cwd=work, env=env, check=True)
        args = _ability_args(work, outputs=["video"], reference_arm="the official code",
                             baseline_mode=mode, framework_python=str(pre))  # fmt: skip
        record: dict = {}
        found = patch._ability(args, work, _sys.executable, out, cond, record)
        return found, record, (work / "pythons.log").read_text()

    # The framework was already as far off as the port: the strong check's failure is excused.
    found, record, log = run("same-gap", port_gap=0.5, framework_gap=0.5)
    assert found == [], found
    assert record["baseline"]["verdict"] == "no worse than the framework"
    assert record["baseline"]["excused"], "what the strong check flagged is kept on record"
    assert f"baseline {pre}" in log, "the framework's baseline runs on the stack before the port"

    # The framework was close and the port is not: the port added the gap. A failure.
    found, record, _ = run("port-worse", port_gap=0.5, framework_gap=0.0)
    assert found and any("worse by more than the margin" in p for p in found), found
    assert record["baseline"]["verdict"] == "worse"

    # Both close: a plain pass, nothing to excuse.
    found, record, _ = run("both-close", port_gap=0.0, framework_gap=0.0)
    assert found == [] and not record["baseline"].get("excused")

    # The framework all but exact, the port further off but well inside the stage's pass
    # limit (Dub-It: 9.5e-7 against 4.8e-7, limit 1e-3): the pass limit is the floor, so no
    # failure -- "no worse than the framework" is not a demand for the framework's last digit.
    found, record, _ = run("both-inside-limit", port_gap=0.005, framework_gap=0.0001)
    assert found == [], found
    step1 = record["baseline"]["stages"]["step1"]
    assert step1["port"] > step1["framework"] * 1.1 and step1["allowed"] == 1e-3
    assert step1["worse"] is False

    # No served mode named: no baseline, said so, and the strong check stands on its own.
    found, record, _ = run("no-mode", port_gap=0.5, framework_gap=0.5, mode=None)
    assert record["baseline"]["ran"] is False and found, "nothing excuses the strong failure"

    # generate.sh does not offer the baseline: recorded, and nothing is excused.
    found, record, _ = run("no-baseline", port_gap=0.5, framework_gap=0.5, honours_baseline=False)
    assert record["baseline"]["ran"] is False and "failed" in record["baseline"]["why"]
    assert found, "a missing baseline must not excuse a strong-check failure"


def test_the_step_count_comes_from_the_mode_not_the_launcher():
    """A standalone decoder is a 1-step diffusion model of its own. Run at a launcher's 30
    (written for the transformer of another mode) its profile was 105 GB and could not be
    loaded, and nothing in the run said the count was wrong.
    """
    from xe_forge.frontend import cli

    row = {"default_steps": 1, "steps_of": "diffusion decoder",
           "steps_source": "diffusion_decoder/config.json:3"}  # fmt: skip
    # Not given: the mode's own count, and where it was read.
    a = SimpleNamespace(steps=None)
    note = cli.resolve_steps(a, row)
    assert a.steps == 1 and a.steps_of == "diffusion decoder"
    assert "own default" in note and "config.json:3" in note
    # Given and different: used, but said out loud.
    a = SimpleNamespace(steps=30)
    note = cli.resolve_steps(a, row)
    assert a.steps == 30 and "WARNING" in note and "is 1" in note
    # Given and the same: nothing to say.
    assert cli.resolve_steps(SimpleNamespace(steps=1), row) is None
    # Nothing says: Xe-Forge's own number, and the report says that is what it is.
    a = SimpleNamespace(steps=None)
    assert "Xe-Forge's default" in cli.resolve_steps(a, {"default_steps": None})
    assert a.steps == cli.DEFAULT_STEPS
    # A sweep's value is prose an agent wrote: a non-number or zero is no default.
    for bad in ("1", 0, -3, True, 1.5):
        a = SimpleNamespace(steps=None)
        cli.resolve_steps(a, {"default_steps": bad})
        assert a.steps == cli.DEFAULT_STEPS, bad
    # --steps no longer has a fixed default, or "not given" could not be told apart.
    p = __import__("argparse").ArgumentParser()
    cli._add_workload_args(p)
    assert p.parse_args([]).steps is None


def test_the_port_runs_the_mode_at_its_own_step_count_and_keeps_it(tmp_path, monkeypatch):
    """The port's context and its later capture use the row's count; a re-run of the same
    directory, past the port, keeps it instead of falling back to the fixed default."""
    from xe_forge.frontend import cli

    answer = tmp_path / "abilities.json"
    answer.write_text(json.dumps({"abilities": [
        {"name": "Standalone decode", "state": "absent", "default_steps": 1,
         "steps_of": "decoder", "steps_source": "config.json:3"}]}))  # fmt: skip
    seen = []

    def fake_agent(step, template, context, *rest):
        seen.append((step, context.get("steps"), context.get("steps_of")))
        return None  # stop after the first session: only the context is under test

    monkeypatch.setattr(cli, "_agent", fake_agent)
    a = SimpleNamespace(ability="Standalone decode", abilities=answer, model="m",
                        framework="fw", batch=1, workload="vision", steps=None, height=64,
                        width=64, frames=1, input_image=[], input_audio=[], prompt="p",
                        negative_prompt=None)  # fmt: skip
    code, _ = cli.port(a, "py", tmp_path, 10, tmp_path / "repos")
    assert code == 1  # the fake session wrote nothing
    assert seen == [("port", 1, "decoder")]
    kept = json.loads((tmp_path / "port" / "steps.json").read_text())
    assert kept == {"default_steps": 1, "steps_of": "decoder", "steps_source": "config.json:3"}
    # A directory already ported: no session, the same count.
    (tmp_path / "port" / "patch.json").write_text(json.dumps({"python": "patched-py"}))
    (tmp_path / "port" / "check.json").write_text(json.dumps({"pass": True}))
    (tmp_path / "stack.json").write_text(
        json.dumps({"python": "patched-py", "patches": [str(tmp_path / "port")]})
    )
    b = SimpleNamespace(**{**vars(a), "steps": None, "steps_of": None})
    code, python = cli.port(b, "py", tmp_path, 10, tmp_path / "repos")
    assert (code, python, b.steps, b.steps_of) == (0, "patched-py", 1, "decoder")


def test_the_sweep_asks_for_each_modes_step_count_and_the_capture_names_what_repeats():
    from xe_forge.claude.generator import render
    from xe_forge.frontend.abilities import digest

    sweep = render("frontend-abilities.md.j2", framework="FW", model="M", python="py",
                   reference="/ref", reference_repo=None, target="/t", filter=None,
                   mode="sweep", previous=None, answer="a.json", repos="/r")  # fmt: skip
    for field in ('"default_steps"', '"steps_of"', '"steps_source"'):
        assert field in sweep, field
    assert "the mode's, not the family's" in sweep
    # The verify pass checks the count against its line, like any other claim.
    got = digest({"abilities": [{"name": "x", "default_steps": 1, "steps_source": "c:3"}]})
    assert got["rows"][0]["default_steps"] == 1 and got["rows"][0]["steps_source"] == "c:3"


def test_a_kernel_the_patch_writes_goes_behind_a_named_op():
    """A port's own Triton kernel, launched straight from Python, was 69% of the device time
    and was never optimized: the profiler records argument shapes only for ops, so analyze
    had no shapes to write a spec from ("launched outside any op"). Every kind of patch --
    a missing model, a missing op, an ability -- may write a kernel, so all three say it."""
    from xe_forge.claude.generator import render
    from xe_forge.frontend import cli

    ctx = {"model": "M", "framework": "FW", "python": "py", "cache": "/c", "inputs": {},
           "precision": "auto", "quantization": "auto", "kv_cache": "auto", "refused": [],
           "answer": "a.json", "framework_notes": [], "workload": "vision", "repos": "/r",
           "what": "x", "reason": "y", "batch": 1, "steps": 4, "height": 64, "width": 64,
           "frames": 1, "input_image": [], "prompt": "p", "negative_prompt": None,
           "reference": None, "ability_fallback": None, "abilities": None,
           "runtime_keys": cli.WORKLOADS["vision"]}  # fmt: skip
    for missing in ("model", "op", "ability"):
        text = " ".join(render("frontend-patch.md.j2", **ctx, missing=missing).split())
        assert "goes behind a named op" in text, missing
        assert "torch.library.custom_op" in text and "register_fake" in text, missing
        assert "framework's own op registry" in text, missing
        assert "records argument shapes only for ops" in text, missing


def test_the_baseline_record_is_json_whatever_the_compare_returns():
    """quality.py returns numpy scalars; a comparison of two is a numpy bool, which json cannot
    write. check.json then failed after the whole port was paid for (SGLang A2V, 12-09)."""
    import numpy as np

    from xe_forge.skills import patch

    judged = {"stages": [
        {"stage": "step1", "metric": "rel", "verdict": "warn",
         "b": [{"ab": {"rel": np.float32(6.3e-7)}}, {"ab": {"rel": np.float64(6.6e-7)}}]},
        {"stage": "frames", "metric": "psnr", "verdict": "pass",
         "b": [{"ab": {"psnr": np.float32(43.0)}}]},
        {"stage": "same", "metric": "rel", "verdict": "identical", "b": []}]}  # fmt: skip
    got = patch._stage_values(judged)
    assert all(type(v) is float for _, v in got.values()), got
    assert got["step1"] == ("rel", float(np.float64(6.6e-7)))
    json.dumps(got)


def test_a_port_whose_check_never_passed_is_checked_again_not_ported_again(tmp_path, monkeypatch):
    """A port written and judged whose check died writing its record (SGLang A2V, 12-09) was
    passed straight to capture on a re-run: patch.json existed, and that was all port() asked.
    Now the re-run runs the check only -- no session is paid for twice -- and goes on only
    when it passes."""
    from xe_forge.frontend import cli

    answer = tmp_path / "abilities.json"
    answer.write_text(json.dumps({"abilities": [
        {"name": "A2V", "state": "absent", "extends": "T2V",
         "required_inputs": ["audio"], "inputs": ["audio"], "outputs": ["video"]}]}))  # fmt: skip
    work = tmp_path / "port"
    work.mkdir()
    (work / "patch.json").write_text(json.dumps({"python": "patched-py"}))
    (work / "patched.json").write_text(json.dumps({"phase": "write"}))
    (work / "validated.json").write_text(json.dumps({"reference_arm": "official"}))
    sessions, checks = [], []
    monkeypatch.setattr(cli, "_agent", lambda step, *r: sessions.append(step))
    verdicts = iter([1, 0])
    monkeypatch.setattr(cli, "_tool", lambda py, *argv, **k: checks.append(argv) or next(verdicts))
    a = SimpleNamespace(ability="A2V", abilities=answer, model="m", framework="fw", batch=1,
                        workload="vision", steps=4, height=64, width=64, frames=1,
                        input_image=[], input_audio=["x.wav"], input_video=[], prompt="p",
                        negative_prompt=None, output_kind=["video"])  # fmt: skip
    # The check fails again: no session ran, nothing was stacked.
    code, _ = cli.port(a, "py", tmp_path, 10, tmp_path / "repos")
    assert code == 1 and sessions == [] and not (tmp_path / "stack.json").exists()
    assert checks[0][:2] == ("patch", "check") and "--reference-arm" in checks[0]
    assert checks[0][checks[0].index("--baseline-mode") + 1] == "T2V"
    # It passes: stacked, and the run goes on under the patched interpreter.
    code, python = cli.port(a, "py", tmp_path, 10, tmp_path / "repos")
    assert (code, python, sessions) == (0, "patched-py", [])
    assert json.loads((tmp_path / "stack.json").read_text())["patches"] == [str(work)]
    # A third run, its check now on record as passed: nothing runs at all.
    (work / "check.json").write_text(json.dumps({"pass": True}))
    assert cli.port(a, "py", tmp_path, 10, tmp_path / "repos") == (0, "patched-py")
    assert len(checks) == 2


def test_every_input_kind_is_also_an_output_kind_with_its_own_artifact_and_compare(tmp_path):
    """One list of kinds for both sides: a mode's output is another's input -- a segmentation
    mode returns the mask an inpainting mode takes, a captioner the text a generator takes. So
    text and mask are outputs too, each with an artifact the check requires and a stage that
    compares it.
    """
    import numpy as np

    from xe_forge.frontend import cli, quality
    from xe_forge.frontend.abilities import KINDS, checked_outputs, kind_of, select
    from xe_forge.skills.patch import OUTPUT_ARTIFACTS, _missing_outputs

    assert KINDS == ("text", "image", "video", "audio", "mask")
    assert set(OUTPUT_ARTIFACTS) == set(KINDS)
    p = __import__("argparse").ArgumentParser()
    cli._add_workload_args(p)
    for k in KINDS:
        assert p.parse_args(["--output-kind", k]).output_kind == [k]

    # The check requires every declared kind; a derived "text" (not a vision run) it does not.
    assert checked_outputs(SimpleNamespace(output_kind=["video", "mask"])) == ["video", "mask"]
    assert checked_outputs(SimpleNamespace(output_kind=[], workload="llm")) == []
    (tmp_path / "output.txt").write_text("a fox")
    assert _missing_outputs(tmp_path, ["text", "mask"]) == ["mask"]
    (tmp_path / "mask").mkdir()
    np.save(tmp_path / "mask" / "m0000.npy", np.zeros((4, 4), np.float32))
    assert _missing_outputs(tmp_path, ["text", "mask"]) == []

    # A mode that returns a mask, or text, is chosen by that output.
    answer = {"abilities": [
        {"name": "edit", "kind": "mode", "state": "absent", "inputs": ["video", "text"],
         "required_inputs": ["video"], "outputs": ["video"]},
        {"name": "segment", "kind": "mode", "state": "absent", "inputs": ["video", "text"],
         "required_inputs": ["video"], "outputs": ["Mask"]},
        {"name": "caption", "kind": "mode", "state": "absent", "inputs": ["video (any clip)"],
         "required_inputs": ["video"], "outputs": ["text"]},
    ]}  # fmt: skip
    for out, name in ((["mask"], "segment"), (["text"], "caption"), (["video"], "edit")):
        row, why = select(answer, ["video"], out, exact_outputs=True)
        assert row and row["name"] == name, why
    # A note in brackets is a role, not a kind; a word that is no kind is named, not dropped
    # in silence.
    assert kind_of("video (pose render)") == "video" and kind_of("hologram") is None
    row, why = select({"abilities": [{"name": "h", "kind": "mode", "state": "absent",
                                      "inputs": ["hologram"], "outputs": ["video"]}]},
                      ["image"], ["video"])  # fmt: skip
    assert row is None and "hologram" in why

    # Each is compared: text by the share of characters that differ, a mask as a picture.
    arms = {}
    for arm, words, m in (("A", "a red fox runs", 1.0), ("B", "a red fox walks", 0.0)):
        d = tmp_path / arm
        d.mkdir()
        (d / "output.txt").write_text(words)
        (d / "mask").mkdir()
        np.save(d / "mask" / "m0000.npy", np.full((8, 8), m, np.float32))
        arms[arm] = [d]
    stages = {s["stage"]: s for s in quality.quality(tmp_path / "prove", arms)["stages"]}
    text = stages["text"]
    assert 0 < text["ab_worst"] < 0.5 and text["verdict"] == "warn", text
    assert stages["mask"]["verdict"] == "fail", stages["mask"]


def test_a_run_writes_what_was_missing_and_what_was_ported_at_every_exit(tmp_path, monkeypatch):
    """OUTCOME.md says, for every run, which kind of thing the framework lacked -- a mode of a
    model it implements, the model itself, or an op -- and whether each was ported. It is
    written at every exit, also when the run stops to have a mode named."""
    from xe_forge.frontend import cli, outcome

    run = tmp_path / "run"
    (run / "port").mkdir(parents=True)
    (run / "mode.json").write_text(json.dumps({"mode": "A2V", "row": {"state": "absent"}}))
    (run / "port" / "missing.json").write_text(json.dumps(
        {"kind": "mode", "what": "A2V", "reason": "the reference serves it"}))  # fmt: skip
    (run / "port" / "patch.json").write_text("{}")
    (run / "port" / "check.json").write_text(json.dumps(
        {"pass": True, "validated": True, "url": "https://x/fw.git", "base": "abc", "files": ["a"],
         "conditioning": {"verdict": "fail"}, "quality": {"verdict": "warn"},
         "reference": "the official pipeline"}))  # fmt: skip
    (run / "patch-1").mkdir()
    (run / "patch-1" / "missing.json").write_text(json.dumps({"kind": "op", "what": "fp8 mm"}))
    rec = outcome.collect(run, SimpleNamespace(model="M", framework="FW", ability="A2V"), 1)
    assert [m["kind"] for m in rec["missing"]] == ["mode", "op"]
    assert rec["ported"][0]["status"] == "PORTED and checked"
    assert rec["ported"][0]["input_is_read"] is True
    assert rec["ported"][1]["status"].startswith("NOT PORTED")
    text = outcome.write(run, SimpleNamespace(model="M", framework="FW", ability="A2V"), 1)
    md = text.read_text()
    assert "missing mode -- the framework implements the model, but not this mode: **A2V**" in md
    assert "missing op" in md and "stopped (exit 1)" in md

    # The CLI writes it on its own, here at the stop for a mode name.
    answer = tmp_path / "abilities.json"
    answer.write_text(json.dumps({"abilities": [
        {"name": "Re-dub", "state": "absent", "inputs": ["video", "audio"],
         "required_inputs": ["video"], "outputs": ["video", "audio"]},
        {"name": "Extend", "state": "absent", "inputs": ["video"], "required_inputs": ["video"],
         "outputs": ["video", "audio"]}]}))  # fmt: skip
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"0")
    out = tmp_path / "run2"
    monkeypatch.setattr(cli, "swept_abilities", lambda a, d, t: 0)
    code = cli.main(["run", "-o", str(out), "--framework", "fw", "--model", "m",
                     "--framework-python", sys.executable, "--workload", "vision",
                     "--abilities", str(answer), "--input-video", str(clip),
                     "--output-kind", "video", "--output-kind", "audio"])  # fmt: skip
    assert code == 2
    listed = (out / "modes.txt").read_text()
    assert "Re-dub [absent]" in listed and "Extend [absent]" in listed and "--mode" in listed
    assert "modes.txt" in (out / "OUTCOME.md").read_text()


def test_a_mode_is_named_by_its_entry_point_so_a_run_can_name_it_before_any_sweep(tmp_path):
    """Two sweeps of one tree named the Wan S2V mode "s2v-14B speech-to-video (...)" and
    "s2v-14B: WanS2V.generate (...)", so a test that named it failed on the next sweep
    (12-11). A name that is the entry point in code is the same in every sweep; what the mode
    is for goes in "description". The check holds the sweep to it."""
    from xe_forge.claude.generator import render
    from xe_forge.frontend.abilities import name_problems, parse_name

    tree = tmp_path / "ref" / "packages" / "p" / "src" / "pkg"
    tree.mkdir(parents=True)
    (tree / "__init__.py").write_text("from pkg.speech import Speaker\n")
    (tree / "speech.py").write_text(
        "class Speaker:\n    def generate(self, image, audio, replace=False):\n        pass\n"
        "\n\nclass DubPipeline:\n    def __call__(self, video):\n        pass\n")  # fmt: skip
    roots = [str(tmp_path / "ref")]
    good = {"abilities": [
        {"name": "pkg.speech:Speaker.generate[replace=False]", "kind": "mode"},
        {"name": "pkg.speech:Speaker.generate[replace=True]", "kind": "mode",
         "extends": "pkg.speech:Speaker.generate[replace=False]"},
        {"name": "pkg.speech:DubPipeline", "kind": "mode", "description": "re-dub a video"},
        {"name": "offload knob", "kind": "control"},  # not nameable by a run: free
    ]}  # fmt: skip
    assert name_problems(good, roots) == []
    assert parse_name("pkg.speech:Speaker.generate[replace=True]") == (
        "pkg.speech",
        "Speaker.generate",
        {"replace": "True"},
    )
    for bad, says in (
        ("speech-to-video (Speaker.generate)", "not <module>:<Symbol>"),
        ("pkg:Speaker.generate", "not defined in"),  # a re-export, not the defining file
        ("pkg.speech:Speaker", "no __call__"),  # the method runs it, not the class
        ("pkg.nowhere:Speaker.generate", "no file for module"),
        ("pkg.speech:Speaker.generate[mode=x]", "selecting argument mode"),
    ):
        got = name_problems({"abilities": [{"name": bad, "kind": "mode"}]}, roots)
        assert got and says in got[0], (bad, got)
    twice = {"abilities": [{"name": "pkg.speech:DubPipeline", "kind": "mode"}] * 2}
    assert "two rows have this name" in name_problems(twice, roots)[0]
    dangling = {"abilities": [{"name": "pkg.speech:DubPipeline", "kind": "mode", "extends": "x"}]}
    assert "which is no row's name" in name_problems(dangling, roots)[0]

    text = render("frontend-abilities.md.j2", model="M", framework="F", python="PY",
                  answer="A.json", target="T", reference="R", reference_repo=None,
                  repos="R", filter="", mode="both", previous=None)  # fmt: skip
    assert "<module>:<Symbol>[<arg>=<value>,...]" in text and '"description"' in text
    assert "abilities check A.json --root R --root T --python PY" in text


def test_a_port_is_timed_against_the_arm_that_judged_it_not_by_its_one_step_check(tmp_path):
    """The check's wall times are 1-step runs that are mostly the load (Animate: 120 s for
    diffusers, 427 s for the port, two generations in it), so they say nothing about speed.
    After both checks pass, each arm runs at the mode's own step count with the load outside
    the timed requests, and the port is compared with the reference and the served mode."""
    from xe_forge.frontend import outcome
    from xe_forge.skills import patch

    work = tmp_path / "port"
    work.mkdir()
    (work / "generate.sh").write_text(
        '#!/bin/bash\n[ "$XE_FORGE_TIMED" = 1 ] || exit 3\n'
        's=10; [ "$XE_FORGE_NATIVE" = 1 ] && s=25; [ "$XE_FORGE_BASELINE" = 1 ] && s=8\n'
        'echo "{\\"load_s\\": 60, \\"requests_s\\": [$s, $s], \\"steps\\": '
        '$XE_FORGE_TIMED_STEPS, \\"settings\\": \\"arm $s\\"}" > "$OUT/timing.json"\n')  # fmt: skip
    args = SimpleNamespace(timed_steps=20, timed_repeat=2, reference_arm="official",
                           baseline_mode="t2v", framework_python=sys.executable)  # fmt: skip
    record = {}
    patch._timing(args, work, sys.executable, record)
    t = record["timing"]
    assert t["arms"]["port"]["median_s"] == 10 and t["arms"]["port"]["steps"] == 20
    assert t["port_vs_reference"] == 2.5 and t["port_vs_served_mode"] == 0.8
    # Not asked: no timing. An arm that cannot run is recorded with why, not dropped.
    rec2 = {}
    patch._timing(SimpleNamespace(timed_steps=None), work, sys.executable, rec2)
    assert "timing" not in rec2
    (work / "generate.sh").write_text("#!/bin/bash\nexit 0\n")
    patch._timing(SimpleNamespace(timed_steps=5, timed_repeat=1, reference_arm=None,
                                  baseline_mode=None), work, sys.executable, rec2)  # fmt: skip
    assert rec2["timing"]["arms"]["port"] == {"ok": False, "wall_s": rec2["timing"]["arms"]["port"]["wall_s"],
                                              "why": "generate.sh wrote no timing.json"}  # fmt: skip

    lines = outcome._speed_lines({"kind": "mode", "timing": t})
    text = "\n".join(lines)
    assert "port vs reference: 2.50x" in text and "model load not counted" in text
    assert "not measured" in outcome._speed_lines({"kind": "mode"})[0]
    assert outcome._speed_lines({"kind": "op", "timing": t}) == []


def test_port_time_times_a_port_checked_before_timing_existed(tmp_path):
    """The decoder port (12-08) was checked and optimized before the timed runs existed.
    `xe-forge port-time` times its arms afterwards -- the port, the reference, and the port
    with the optimized kernel under it -- and writes them where a timed check would have."""
    from xe_forge.frontend import cli

    run = tmp_path / "run"
    work = run / "port"
    work.mkdir(parents=True)
    (work / "check.json").write_text(json.dumps({
        "pass": True, "validated": True, "official": {"arm": "diffusers decode", "verdict": "pass"},
        "baseline": {"ran": True, "mode": "t2v"}}))  # fmt: skip
    (work / "patch.json").write_text(json.dumps({"python": sys.executable}))
    (work / "steps.json").write_text(json.dumps({"default_steps": 1}))
    fast = tmp_path / "fast.sh"
    fast.write_text('#!/bin/bash\nexport FAST=1\nexec python3 "$@"\n')
    fast.chmod(0o755)
    (work / "generate.sh").write_text(
        '#!/bin/bash\n[ "$XE_FORGE_TIMED" = 1 ] || exit 3\n'
        '[ "$XE_FORGE_BASELINE" = 1 ] && exit 9\n'
        's=4; [ "$XE_FORGE_NATIVE" = 1 ] && s=6; case "$FRAMEWORK_PYTHON" in *fast.sh) s=2;; esac\n'
        'echo "{\\"requests_s\\": [$s], \\"steps\\": $XE_FORGE_TIMED_STEPS}" > "$OUT/timing.json"\n')  # fmt: skip
    code = cli.main(["port-time", str(run), "--framework-python", sys.executable,
                     "--arm", f"optimized={fast}", "--no-served-mode", "--repeat", "1"])  # fmt: skip
    assert code == 0
    t = json.loads((work / "check.json").read_text())["timing"]
    assert set(t["arms"]) == {"port", "reference", "optimized"}  # served mode skipped
    assert t["port_vs_reference"] == 1.5 and t["vs_reference"]["optimized"] == 3.0
    md = (run / "OUTCOME.md").read_text()
    assert "optimized vs reference: 3.00x" in md and "port vs reference: 1.50x" in md
    # A run older than the outcome files says so; it is not "stopped (exit None)".
    assert "status not recorded" in md and "stopped (exit None)" not in md
    # A port checked before the strong check existed names no reference arm in check.json;
    # --reference-arm says what its XE_FORGE_NATIVE=1 arm runs, and that arm is timed.
    (work / "check.json").write_text(json.dumps({"pass": True}))
    code = cli.main(["port-time", str(run), "--framework-python", sys.executable,
                     "--reference-arm", "the official code", "--repeat", "1"])  # fmt: skip
    assert code == 0
    t = json.loads((work / "check.json").read_text())["timing"]
    assert set(t["arms"]) == {"port", "reference"} and t["port_vs_reference"] == 1.5
    # A port with no passed check is not timed.
    (work / "check.json").write_text(json.dumps({"pass": False}))
    assert cli.main(["port-time", str(run), "--framework-python", sys.executable]) == 1


def test_the_settings_the_user_gave_are_checked_on_the_ports_own_output(tmp_path):
    """The A2V mode takes num_frames, but the port left it out: the mode derived 9 frames from
    the 0.69 s sound file, the check passed, and the capture was refused two hours later for
    not being the 17 frames asked for. So the check reads the frames and size of the port's
    output and fails a setting that was dropped; a rounding to the model's grid is not one.
    """
    import numpy as np

    from xe_forge.skills.patch import _made_shape, _settings_problems

    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(9):
        np.save(frames / f"f{i:04d}.npy", np.zeros((512, 768, 3), np.float32))
    asked = SimpleNamespace(frames=17, height=512, width=768)
    record: dict = {}
    problems = _settings_problems(asked, tmp_path, record)
    assert len(problems) == 1 and "frames: asked for 17, the port made 9" in problems[0]
    assert record["settings"]["made"]["frames"] == 9
    # 9 asked is what was made; a 1-frame rounding (16 asked, 17 made) is not a dropped setting.
    assert _settings_problems(SimpleNamespace(frames=9, height=512, width=768), tmp_path, {}) == []
    r: dict = {}
    assert _settings_problems(SimpleNamespace(frames=10, height=500, width=768), tmp_path, r) == []
    assert r["settings"]["rounded"] == ["frames 10 -> 9", "height 500 -> 512"]
    # A size that was dropped fails the same way.
    assert "width: asked for 1024" in _settings_problems(
        SimpleNamespace(frames=9, height=512, width=1024), tmp_path, {})[0]  # fmt: skip
    # A still image: its size from the PNG header, no frame count to judge.
    still = tmp_path / "still"
    still.mkdir()
    head = b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR"
    (still / "output.png").write_bytes(head + (640).to_bytes(4, "big") + (480).to_bytes(4, "big"))
    assert _made_shape(still) == {"height": 480, "width": 640, "from": "output.png"}
    assert _settings_problems(SimpleNamespace(frames=1, height=480, width=640), still, {}) == []
    # Nothing readable (an .mp4 only) and nothing asked: nothing judged.
    assert _settings_problems(SimpleNamespace(frames=17, height=512, width=768),
                              tmp_path / "none", {}) == []  # fmt: skip
    assert _settings_problems(SimpleNamespace(), tmp_path, {}) == []


def test_port_judge_and_capture_are_told_to_pass_the_settings_given():
    """The capture prompt used to say a sound file's duration decides the frame count, and
    both A2V runs then dropped num_frames. Each prompt that runs the mode now says: pass the
    frames and size asked for when the mode takes them, never let the mode derive them.
    """
    from xe_forge.claude.generator import render
    from xe_forge.frontend import cli

    a = SimpleNamespace(workload="vision", batch=1, steps=4, height=512, width=768, frames=17,
                        input_image=[], input_audio=["/x/clip.wav"], prompt="p",
                        negative_prompt=None)  # fmt: skip
    ctx = dict(model="m", framework="fw", python="py", cache="/c", inputs={}, precision="auto",
               quantization="auto", kv_cache="auto", refused=[], answer="a.json",
               framework_notes=[], workload="vision", runtime_keys=cli.WORKLOADS["vision"],
               repos="/r", what="x", reason="y", ability="A2V", reference=None,
               ability_fallback=None, abilities=None, **cli.workload(a))  # fmt: skip
    texts = {"capture": render("frontend-capture.md.j2", **ctx),
             "judge": render("frontend-port-validate.md.j2", **ctx, missing="ability",
                             handoff="{}", repo="fw", base="abc", outputs=["video"],
                             baseline_mode=None),
             "port write": render("frontend-patch.md.j2", **ctx, missing="ability",
                                  phase="write")}  # fmt: skip
    for name, text in texts.items():
        flat = " ".join(text.split())
        assert "The settings the user gave: 17 frames, 768x512." in flat, name
        assert "do not let the mode derive it from an input" in flat, name
    assert "duration decides how many frames" not in " ".join(texts["capture"].split())
    still = render("frontend-capture.md.j2", **{**ctx, "frames": 1})
    assert "The settings the user gave: 768x512." in " ".join(still.split())


def test_the_noise_of_repeated_runs_widens_what_the_port_may_differ_by():
    """One run of each arm cannot tell noise from a defect: Dub-It's sound was "port worse" in
    the judge's run and "port better" in the next. So each reference arm runs several times,
    its own spread is the noise, and the allowance is the framework's gap times the margin
    plus that noise -- added as squared errors, so a PSNR goes through its linear form.
    """
    import math

    from xe_forge.skills.patch import _allowance, _noise

    assert _allowance("rel", 1e-4, 1.1, None) == pytest.approx(1.1e-4)
    assert _allowance("rel", 1e-4, 1.1, 5e-4) == pytest.approx(6.1e-4)
    # PSNR: no noise is the old rule, theirs - 10 log10(1.1).
    assert _allowance("psnr", 50.0, 1.1, None) == pytest.approx(50 - 10 * math.log10(1.1))
    # 50 dB framework gap plus 50 dB of noise: twice the squared error, 3 dB less, then the margin.
    assert _allowance("psnr", 50.0, 1.0, 50.0) == pytest.approx(50 - 10 * math.log10(2))
    assert _allowance("psnr", float("inf"), 1.1, None) == float("inf")
    a = {
        "stages": [
            {"stage": "step1", "metric": "rel", "a_spread_ab": 2e-4},
            {"stage": "audio_mel", "metric": "psnr", "a_spread_ab": 45.0},
            {"stage": "image", "metric": "psnr", "a_spread_ab": float("inf")},
        ]
    }
    b = {
        "stages": [
            {"stage": "step1", "metric": "rel", "a_spread_ab": 5e-4},
            {"stage": "audio_mel", "metric": "psnr", "a_spread_ab": 41.0},
        ]
    }
    # The widest of the two references; an exact one (inf dB) has no noise.
    assert _noise(a, b) == {"step1": 5e-4, "audio_mel": 41.0}


def test_the_sound_is_gated_by_its_spectrum_and_its_waveform_only_recorded(tmp_path):
    """A waveform compare fails two runs that sound the same with another phase. The spectrum
    gates; the waveform is measured and written down, and can no longer fail a port alone.
    """
    from xe_forge.frontend import quality

    roles = {s[0]: s[1] for s in quality._STAGES}
    assert roles["audio"] == "record" and roles["audio_mel"] == "gate"
    stages = [
        {"stage": "audio", "role": "record", "verdict": "fail"},
        {"stage": "audio_mel", "role": "gate", "verdict": "pass"},
    ]
    fails = [s for s in stages if s["verdict"] == "fail" and s["role"] != "record"]
    assert fails == []
    assert "record" in (quality.__doc__ or "") and "spectrum" in (quality.__doc__ or "")


def test_the_port_check_runs_each_arm_several_times(tmp_path):
    """--check-repeat N: the reference and the port of the mode, and the framework's served mode
    and its reference, each N times; the baseline record says how many."""
    import sys as _sys

    from xe_forge.skills import patch

    work = tmp_path / "w"
    work.mkdir()
    _fake_baseline_generate(work, port_gap=0.5, framework_gap=0.5)
    out, cond = work / "out", work / "cond"
    out.mkdir()
    cond.mkdir()
    env = {**patch._env(), "FRAMEWORK_PYTHON": _sys.executable, "OUT": str(out)}
    subprocess.run(["bash", str(work / "generate.sh")], cwd=work, env=env, check=True)
    args = _ability_args(work, outputs=["video"], reference_arm="the official code",
                         baseline_mode="t2v", framework_python=_sys.executable,
                         check_repeat=3)  # fmt: skip
    record: dict = {}
    patch._ability(args, work, _sys.executable, out, cond, record)
    log = (work / "pythons.log").read_text().splitlines()
    assert sum(1 for x in log if x.startswith("baseline native ")) == 3
    assert sum(1 for x in log if x.startswith("baseline ") and "native" not in x) == 3
    assert sum(1 for x in log if x.startswith("native ")) == 3
    assert record["baseline"]["repeat"] == 3


def test_a_capture_s_measured_times_do_not_make_it_other_work():
    """Dub-It's launcher kept load_s, warmup_s, measured_s and card_peak_GiB in the runtime; they
    differ on every capture, and prove refused its own six good captures as "different work".
    The settings still decide; the measurements do not."""
    from xe_forge.frontend.compare import _settings

    a = {"steps": 8, "frames": 17, "load_s": 97.4, "warmup_s": 12.1, "measured_s": 8.2,
         "card_peak_GiB": 14.45, "stage_init_timeout": 1800, "timings_s": [1, 2]}  # fmt: skip
    b = {**a, "load_s": 101.0, "warmup_s": 11.7, "measured_s": 8.4, "card_peak_GiB": 14.5,
         "timings_s": [3]}  # fmt: skip
    assert _settings(a) == _settings(b)
    assert ("stage_init_timeout", "1800") in _settings(a), "a timeout is a setting, not a time"
    assert _settings(a) != _settings({**a, "steps": 30})
