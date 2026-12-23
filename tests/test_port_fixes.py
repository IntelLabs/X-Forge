"""Gaps found in review of mode porting: each test pins one fix."""

import argparse

from x_forge.frontend import cli
from x_forge.skills import _patch_scoring_args


def _missing_choices() -> tuple:
    p = argparse.ArgumentParser()
    _patch_scoring_args(p)
    return next(a.choices for a in p._actions if a.dest == "missing")


def test_check_missing_is_always_a_choice_the_check_accepts():
    # Every kind the capture prompt lets the agent report, plus an unexpected one.
    for kind in ("model", "op", "precision", "something-else"):
        assert cli.check_missing(kind) in _missing_choices()
    assert cli.check_missing("model") == "model"
    assert cli.check_missing("precision") == "op"


def _wav(path, data, rate=48000):
    import wave

    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())


def test_a_sound_gate_does_not_stop_the_picture_being_promoted(tmp_path):
    """A run with a WAV but no step-1 artifact: the picture is still promoted to a gate, so a
    picture past its hard limit fails the run even though the sound is identical."""
    import numpy as np

    from x_forge.frontend import quality

    rng = np.random.default_rng(0)
    tone = 0.3 * np.sin(np.linspace(0, 2000, 48000))
    frame = rng.uniform(-1, 1, (32, 32, 3))
    for arm, noise in (("a", 0.0), ("b", 0.5)):
        _wav(tmp_path / arm / "output.wav", tone)
        (tmp_path / arm / "frames").mkdir(parents=True)
        for i in range(2):
            np.save(
                tmp_path / arm / "frames" / f"f{i:04d}.npy",
                frame + noise * rng.standard_normal(frame.shape),
            )
    got = quality.quality(tmp_path, {"A": [tmp_path / "a"], "B": [tmp_path / "b"]})
    stages = {s["stage"]: s for s in got["stages"]}
    assert stages["audio_mel"]["verdict"] == "identical"
    assert "promoted to gate" in stages["image"]["role"]
    assert got["verdict"] != "identical" and got["verdict"] != "pass"


def test_sound_alone_still_gates_when_no_picture_was_saved(tmp_path):
    import numpy as np

    from x_forge.frontend import quality

    tone = 0.3 * np.sin(np.linspace(0, 2000, 48000))
    for arm in ("a", "b"):
        _wav(tmp_path / arm / "output.wav", tone)
    got = quality.quality(tmp_path, {"A": [tmp_path / "a"], "B": [tmp_path / "b"]})
    assert got["verdict"] == "identical"


def _generate(work, body):
    script = work / "gen.py"
    script.write_text(
        "import os, numpy as np\nfrom pathlib import Path\n"
        "out = Path(os.environ['OUT']); (out / 'frames').mkdir(parents=True, exist_ok=True)\n"
        "native = os.environ.get('X_FORGE_NATIVE') == '1'\n"
        "base = os.environ.get('X_FORGE_BASELINE') == '1'\n"
        "cond = os.environ.get('X_FORGE_CONDITION', '1') != '0'\n" + body
    )
    (work / "generate.sh").write_text(f'exec "$FRAMEWORK_PYTHON" {script}\n')


def _check_ability(work, **kw):
    import subprocess
    import sys
    from types import SimpleNamespace

    from x_forge.skills import patch

    out, cond = work / "out", work / "cond"
    out.mkdir()
    cond.mkdir()
    env = {**patch._env(), "FRAMEWORK_PYTHON": sys.executable, "OUT": str(out)}
    subprocess.run(["bash", str(work / "generate.sh")], cwd=work, env=env, check=True)
    args = SimpleNamespace(
        **{
            "dir": str(work),
            "missing": "ability",
            "outputs": ["video"],
            "reference_arm": "the model's own code",
            "reference_unavailable": None,
            "no_reference": False,
            "baseline_mode": ["served"],
            "framework_python": sys.executable,
            **kw,
        }
    )
    record: dict = {}
    return patch._ability(args, work, sys.executable, out, cond, record), record


def test_a_baseline_cannot_excuse_a_stage_it_never_measured(tmp_path):
    """The port's step-1 latent is far off the reference; the served mode the baseline runs
    saves only frames, which agree. Nothing measured the latent against the framework, so
    the strong failure stands and goes to the diagnosis."""
    work = tmp_path / "w"
    work.mkdir()
    _generate(
        work,
        (
            "v = 5.0 if not cond else 1.0 if (native or base) else 1.5\n"
            "np.save(out / 'frames' / 'f0000.npy', np.full((8, 8, 3), 0.1 if cond else 0.5, np.float32))\n"
            "if not base:\n"
            "    np.save(out / 'latent_step1.npy', np.full((4, 8), v, np.float32))\n"
        ),
    )
    found, record = _check_ability(work)
    assert record["baseline"]["ran"] is True
    assert "step1" not in record["baseline"]["stages"]
    assert found, "a stage the baseline has no value for is not excused"
    assert not record["baseline"].get("excused")
    assert record["validated"] is False and record["diagnosable"] is True


def test_a_failed_port_repeat_is_neither_excused_nor_diagnosed(tmp_path):
    """A repeat of the port crashes: no distance was measured, so a baseline that ran cannot
    excuse it and there is no gap for a diagnosis to find the cause of."""
    work = tmp_path / "w"
    work.mkdir()
    _generate(
        work,
        (
            "runs = Path(__file__).parent / 'port-runs'\n"
            "if not native and not base and cond:\n"
            "    n = int(runs.read_text()) + 1 if runs.exists() else 1\n"
            "    runs.write_text(str(n))\n"
            "    if n > 1:\n"
            "        raise SystemExit('the port crashed')\n"
            "v = 1.0 if cond else 5.0\n"
            "np.save(out / 'latent_step1.npy', np.full((4, 8), v, np.float32))\n"
            "np.save(out / 'frames' / 'f0000.npy', np.full((8, 8, 3), v / 10, np.float32))\n"
        ),
    )
    found, record = _check_ability(work, check_repeat=2)
    assert found == ["repeat 2 of the port run failed: the port crashed"], found
    assert not record["baseline"].get("excused")
    assert record["validated"] is False
    assert record["diagnosable"] is False


def test_a_port_checked_only_by_the_weak_check_is_not_validated(tmp_path):
    """No reference arm and no reason given: the weak check passes, but the record must not
    read as a validated port (OUTCOME.md would say 'PORTED and checked')."""
    from x_forge.frontend import outcome

    work = tmp_path / "w"
    work.mkdir()
    _generate(
        work,
        (
            "v = 1.0 if cond else 5.0\n"
            "np.save(out / 'latent_step1.npy', np.full((4, 8), v, np.float32))\n"
            "np.save(out / 'frames' / 'f0000.npy', np.full((8, 8, 3), v / 10, np.float32))\n"
        ),
    )
    found, record = _check_ability(work, check_repeat=1, reference_arm=None)
    assert found == []
    assert record["validated"] is False
    (work / "patch.json").write_text("{}")
    (work / "check.json").write_text(__import__("json").dumps({**record, "pass": True}))
    assert "NOT VALIDATED" in outcome._status(outcome._patch(work, "mode"))


def _port_rounds(tmp_path, monkeypatch, rec, a, code, python="stack-before-port"):
    import json

    from x_forge.skills import patch as patch_skill

    timed, calls = [], []

    def fake_timing(args, work, py, record, extra=None):
        timed.append((py, args.framework_python))
        record["timing"] = {"steps": args.timed_steps}

    def agent(name, template, ctx, wd, answer, py, turns):
        calls.append(name)
        got = {
            "verdict": "pass",
            "cause": "1",
            "where": "w",
            "seen": "s",
            "why": "y",
            "deciding_test": "t",
            "tests": [{"id": "t", "by": "diagnosis", "numbers": {"x": 1}, "output": "out.json"}],
        }
        (wd / "out.json").write_text("{}")
        (wd / answer).write_text(json.dumps(got))
        return got

    monkeypatch.setattr(patch_skill, "_timing", fake_timing)
    monkeypatch.setattr(cli, "_agent", agent)
    work = tmp_path / "port"
    work.mkdir(parents=True)
    (work / "check.json").write_text(json.dumps(rec))
    got = cli._port_rounds(a, python, work, {}, ["patch", "check"], [], 10, code)
    return got, calls, timed


def test_port_rounds_zero_keeps_a_check_that_passed_with_a_warn(tmp_path, monkeypatch):
    """--port-rounds 0 means no diagnosis: a check that passed (a warn, so 'diagnosable')
    stands, and one that failed stays failed. Neither starts an agent."""
    from types import SimpleNamespace

    rec = {"pass": True, "diagnosable": True, "official": {"arm": "ref"}}
    got, calls, _ = _port_rounds(
        tmp_path / "ok", monkeypatch, rec, SimpleNamespace(port_rounds=0), code=0
    )
    assert got == 0 and calls == []
    rec = {"pass": False, "diagnosable": True, "official": {"arm": "ref"}}
    got, calls, _ = _port_rounds(
        tmp_path / "bad", monkeypatch, rec, SimpleNamespace(port_rounds=0), code=1
    )
    assert got == 1 and calls == []


def test_an_accepted_port_times_the_served_mode_on_the_stack_before_the_port(tmp_path, monkeypatch):
    """The check runs the served mode on the interpreter the port started from; timing a
    port the diagnosis accepted must use the same one, not --framework-python (unset when
    the run built its venv, and older than a stack earlier patches left)."""
    from types import SimpleNamespace

    rec = {"pass": False, "diagnosable": True, "official": {"arm": "ref"}}
    a = SimpleNamespace(port_rounds=2, workload="vision", steps=4, framework_python=None)
    got, _, timed = _port_rounds(tmp_path, monkeypatch, rec, a, code=1)
    assert got == 0 and timed and timed[0][1] == "stack-before-port"


def test_the_sweep_gets_the_interpreter_the_run_resolved(tmp_path, monkeypatch):
    """A run without --framework-python builds its venv; the sweep must be handed that
    interpreter, not None in its argv."""
    import json
    from pathlib import Path
    from types import SimpleNamespace

    seen = []

    def fake_main(argv):
        seen.append(argv)
        out = Path(argv[argv.index("-o") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "abilities.json").write_text(json.dumps({"abilities": []}))
        return 0

    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.setattr(cli, "CACHE", tmp_path / "cache")
    (tmp_path / "tree").mkdir()
    a = SimpleNamespace(
        workload="vision",
        model="M",
        framework="FW",
        framework_python=None,
        target=str(tmp_path / "tree"),
        abilities=None,
    )
    assert cli.swept_abilities(a, tmp_path / "run", 10, "/built/venv/python") == 0
    argv = seen[0]
    assert argv[argv.index("--framework-python") + 1] == "/built/venv/python"
    assert None not in argv


def _diag(output="fp32.json", verdict="pass", cause="1"):
    return {
        "verdict": verdict,
        "cause": cause,
        "where": "w",
        "seen": "s",
        "why": "y",
        "deciding_test": "t",
        "tests": [{"id": "t", "by": "diagnosis", "numbers": {"x": 1}, "output": output}],
    }


def test_a_diagnosis_cannot_rest_on_a_file_written_before_it_started(tmp_path):
    """The port folder holds the judge's and the check's files (check.json among them): one
    of those named as the deciding test's output is not a test the diagnosis ran."""
    import os
    import time

    from x_forge.frontend.abilities import diagnosis_problems

    work, ddir = tmp_path / "port", tmp_path / "port" / "diagnose-1"
    ddir.mkdir(parents=True)
    old = work / "check.json"
    old.write_text("{}")
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    started = time.time()
    got = diagnosis_problems(_diag("check.json"), [ddir, work], since=started)
    assert any("written before this diagnosis" in p for p in got), got
    (ddir / "fp32.json").write_text("{}")
    assert diagnosis_problems(_diag("fp32.json"), [ddir, work], since=started) == []


def test_a_diagnosis_output_outside_its_folders_does_not_count(tmp_path):
    from x_forge.frontend.abilities import diagnosis_problems

    ddir = tmp_path / "d"
    ddir.mkdir()
    outside = tmp_path / "elsewhere.json"
    outside.write_text("{}")
    for where in (str(outside), "../elsewhere.json"):
        got = diagnosis_problems(_diag(where), [ddir])
        assert any("does not exist under" in p for p in got), (where, got)


def test_unproven_cannot_stand_on_outputs_inspect_could_not_read(tmp_path):
    from x_forge.frontend.abilities import diagnosis_problems

    (tmp_path / "fp32.json").write_text("{}")
    summary = {"structured": False, "outputs": {"image": {"uninspected": "ImportError: PIL"}}}
    got = diagnosis_problems(_diag(verdict="unproven", cause="5"), [tmp_path], summary)
    assert any("could not look at image" in p for p in got), got
    summary = {"structured": False, "outputs": {"image": {"structured": False}}}
    assert diagnosis_problems(_diag(verdict="unproven", cause="5"), [tmp_path], summary) == []


def test_the_judge_runs_the_check_with_the_settings_the_run_checks(tmp_path, monkeypatch):
    """The run's check is told the frames, height, width and prompt the user gave; the judge
    must be told to run it with the same flags, or it passes a check the run's then fails on
    a setting it never saw."""
    import json
    import shlex
    from types import SimpleNamespace

    from x_forge.claude.render import render

    answer = tmp_path / "abilities.json"
    answer.write_text(
        json.dumps(
            {
                "abilities": [
                    {
                        "name": "Mode",
                        "state": "absent",
                        "kind": "mode",
                        "inputs": ["audio"],
                        "required_inputs": ["audio"],
                        "outputs": ["video"],
                    }
                ]
            }
        )
    )
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("p\n")
    contexts = {}

    def fake_agent(step, template, context, cwd, ans, python, turns):
        cwd.mkdir(parents=True, exist_ok=True)
        contexts[ans] = context
        got = (
            {"phase": "write", "handoff": {}}
            if ans == "patched.json"
            else {"reference_arm": "the model's own code"}
        )
        (cwd / ans).write_text(json.dumps(got))
        (cwd / "patch.json").write_text(json.dumps({"python": "/patched/python"}))
        return got

    calls = []
    monkeypatch.setattr(cli, "_agent", fake_agent)
    monkeypatch.setattr(cli, "_tool", lambda *a, **k: calls.append(a) or 0)
    a = SimpleNamespace(
        ability="Mode",
        abilities=answer,
        model="M",
        framework="FW",
        workload="vision",
        batch=1,
        steps=4,
        height=480,
        width=832,
        frames=17,
        input_image=[],
        input_audio=["a.wav"],
        input_video=[],
        prompt="p",
        negative_prompt=None,
        precision="bfloat16",
        quantization="auto",
        kv_cache="auto",
        framework_note=[],
        inputs={"prompts": {"file": str(prompts)}},
    )
    code, _ = cli.port(a, "py", tmp_path / "run", 10, tmp_path / "repos")
    assert code == 0
    argv = next(list(c) for c in calls if "check" in c)
    ctx = contexts["validated.json"]
    judge = render(
        "frontend-port-validate.md.j2", **{**ctx, "python": "py", "answer": "validated.json"}
    )
    told = shlex.split(ctx["check_settings"])
    for flag in ("--frames", "--height", "--width", "--prompt-file", "--precision"):
        assert flag in argv and flag in told, flag
        assert argv[argv.index(flag) + 1] == told[told.index(flag) + 1]
    assert ctx["check_settings"] in judge


def test_a_port_folder_is_not_resumed_under_another_mode(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    run = tmp_path / "run"
    work = run / "port"
    work.mkdir(parents=True)
    (work / "missing.json").write_text(json.dumps({"kind": "mode", "what": "pkg.a:ModeA"}))
    (work / "patch.json").write_text(json.dumps({"python": "/patched/python"}))
    (work / "check.json").write_text(json.dumps({"pass": True}))
    (run / "stack.json").write_text(
        json.dumps({"python": "/patched/python", "patches": [str(work)]})
    )
    monkeypatch.setattr(cli, "_agent", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    a = SimpleNamespace(ability="pkg.b:ModeB", abilities=None, workload="vision", steps=4)
    code, python = cli.port(a, "py", run, 10, tmp_path / "repos")
    assert code == 1 and python == "py"
    # The same mode resumes as before.
    a = SimpleNamespace(ability="pkg.a:ModeA", abilities=None, workload="vision", steps=4)
    assert cli.port(a, "py", run, 10, tmp_path / "repos") == (0, "/patched/python")
