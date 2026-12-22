"""run_dir/OUTCOME.md and outcome.json: what the framework was missing, what was ported, and
what came of it -- one file to read after a run, written at every exit of ``x-forge run``.

Everything here is read back from the records the steps leave on disk, never from what a
step printed, so a run stopped half-way and resumed later is described the same way.

What can be missing, by kind:
  mode       -- the framework runs the model, but not the mode the run named (port/)
  model      -- the framework has no implementation of the model at all (patch-N/)
  op         -- the model runs, but an op it needs has no kernel on this device (patch-N/)
  precision  -- a number format this device cannot run: nothing can be patched, the run stops
"""

from __future__ import annotations

import json
from pathlib import Path

KIND_TEXT = {
    "mode": "missing mode -- the framework implements the model, but not this mode",
    "ability": "missing mode -- the framework implements the model, but not this mode",
    "model": "missing model -- the framework has no implementation of this model",
    "op": "missing op -- an op the model needs has no implementation on this device",
    "precision": "missing precision -- a number format this device cannot run",
    "unknown": "missing (the kind was not recorded: a patch from before missing.json)",
}


def _json(p: Path) -> dict:
    try:
        got = json.loads(p.read_text())
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {"value": got}


_CAUSES = {"1": "rounding", "2": "the arms' setups differ", "3": "run-to-run spread",
           "4": "a defect in the port", "5": "not measured"}  # fmt: skip


def _patch(work: Path, default_kind: str) -> dict:
    """One patch directory as a record: what it adds and whether its check held."""
    missing = _json(work / "missing.json")
    check = _json(work / "check.json")
    patch = _json(work / "patch.json")
    judged = _json(work / "validated.json")
    rec = {
        "dir": str(work),
        "kind": missing.get("kind") or default_kind,
        "what": missing.get("what"),
        "reason": missing.get("reason"),
        "written": (work / "patch.json").is_file(),
        "repo": check.get("url") or patch.get("repo"),
        "base": check.get("base") or patch.get("base"),
        "head": check.get("head"),
        "files": check.get("files") or [],
        "patch": check.get("patch"),
        "check_pass": check.get("pass") if check else None,
    }
    if check.get("conditioning"):
        v = (check["conditioning"] or {}).get("verdict")
        # The weak check withholds the input: an output that changes is what it wants.
        rec["input_is_read"] = None if v is None else v not in ("pass", "identical")
    official = check.get("official") or {}
    if official.get("arm"):
        # An ability port: the strong check, against another implementation of the mode.
        rec["compare"] = {"verdict": official.get("verdict"), "against": official["arm"]}
        base = check.get("baseline") or {}
        if base.get("excused"):
            rec["compare"]["excused"] = "the framework's own mode is as far from it"
        if base.get("mode") and not base.get("ran"):
            rec["compare"]["no_baseline"] = base.get("why") or "no served mode ran"
        prec = official.get("precision") or {}
        if prec.get("match") is False:
            rec["compare"]["precision"] = (prec.get("port"), prec.get("reference"))
    elif check.get("quality") and not check.get("conditioning"):
        # An op or model patch: against the framework's own path.
        rec["compare"] = {"verdict": (check["quality"] or {}).get("verdict"),
                          "against": check.get("reference")}  # fmt: skip
    if "validated" in check:
        rec["validated"] = bool(check["validated"])
    if judged.get("reference_unavailable"):
        rec["unjudged"] = judged["reference_unavailable"]
    if judged.get("notes"):
        # What the judge tested and found, short: the full text is in validated.json.
        rec["judge_notes"] = " ".join(str(judged["notes"]).split())[:600]
    diagnoses = []
    for d in sorted(work.glob("diagnose-*"), key=lambda p: int(p.name.split("-")[-1])
                    if p.name.split("-")[-1].isdigit() else 0):  # fmt: skip
        got, verdict = _json(d / "diagnosis.json"), _json(d / "verdict.json")
        tests = {t.get("id"): t for t in got.get("tests") or [] if isinstance(t, dict)}
        deciding = tests.get(got.get("deciding_test")) or {}
        diagnoses.append({"round": d.name.split("-")[-1],
                          "verdict": verdict.get("verdict") or got.get("verdict"),
                          "refused": verdict.get("refused") or [], "cause": got.get("cause"),
                          "where": got.get("where"), "why": got.get("why"),
                          "deciding": {k: deciding.get(k) for k in ("what", "numbers")}})  # fmt: skip
    if diagnoses:
        rec["diagnoses"] = diagnoses
    if str(check.get("passed_by") or "").startswith("diagnosis"):
        rec["passed_by"] = check["passed_by"]
    # check.json native_s/patched_s are the 1-step correctness runs, mostly the load: not a
    # speed, so not shown. The speed is "timing", from the X_FORGE_TIMED=1 runs.
    t = check.get("timing")
    if isinstance(t, dict):
        rec["timing"] = t
    elif t:
        rec["timing"] = {"absent": str(t)}
    return rec


def _status(rec: dict) -> str:
    if not rec["written"]:
        return "NOT PORTED -- the patch was not written"
    if rec["check_pass"] is None:
        return "written, NOT CHECKED"
    if not rec["check_pass"]:
        return "written, its check FAILED"
    if rec.get("passed_by") == "diagnosis (pass)":
        return ("PORTED: the check left a gap to the reference, and a diagnosis measured that "
                "the port does not cause it")  # fmt: skip
    if rec.get("passed_by") == "diagnosis (unproven)":
        return ("ported, but NOT VALIDATED: the outputs look alike and no defect was found, "
                "but the cause of the gap to the reference is not measured")  # fmt: skip
    if rec.get("validated") is False:
        return "ported, check passed, but NOT VALIDATED against another implementation"
    return "PORTED and checked"


def collect(run_dir: Path, a=None, code: int | None = None) -> dict:
    run_dir = Path(run_dir)
    mode = _json(run_dir / "mode.json")
    rec: dict = {
        "run_dir": str(run_dir),
        "model": getattr(a, "model", None),
        "framework": getattr(a, "framework", None),
        "exit_code": code,
        "mode": mode.get("mode") or getattr(a, "ability", None),
        "mode_state": (mode.get("row") or {}).get("state"),
        "mode_description": (mode.get("row") or {}).get("description"),
        "modes_listed": (run_dir / "modes.txt").is_file() and not mode,
        "missing": [],
        "ported": [],
    }
    port = run_dir / "port"
    works = ([port] if port.is_dir() else []) + sorted(
        (p for p in run_dir.glob("patch-*") if p.is_dir()), key=lambda p: p.name
    )
    for w in works:
        r = _patch(w, "mode" if w.name == "port" else "unknown")
        if w.name == "port" and not r["what"]:
            r["what"] = rec["mode"]  # a port from before missing.json
        rec["missing"].append({k: r[k] for k in ("kind", "what", "reason")})
        r["status"] = _status(r)
        rec["ported"].append(r)
    captured = _json(run_dir / "captured.json")
    if captured.get("unsupported") == "precision":
        rec["missing"].append({"kind": "precision", "what": captured.get("what"),
                               "reason": captured.get("reason")})  # fmt: skip
    if captured.get("fits") is False:
        rec["does_not_fit"] = captured.get("reason")
    rec["captured"] = (run_dir / "capture.json").is_file()
    summary = run_dir / "results" / "summary.json"
    if summary.is_file():
        try:
            rows = json.loads(summary.read_text())
        except ValueError:
            rows = []
        rec["kernels"] = [{"kernel": r.get("kernel"), "outcome": r.get("outcome"),
                           "speedup": r.get("speedup"), "kind": r.get("kind"),
                           "patch": r.get("pr")}
                          for r in rows if isinstance(r, dict) and r.get("exit_code") is not None]  # fmt: skip
    cmp = _json(run_dir / "prove" / "compare.json")
    total = [r for r in cmp.get("rows") or [] if r.get("workload_id") == "TOTAL"]
    if total:
        rec["model_speedup"] = total[0].get("speedup")
    return rec


def _speed_lines(r: dict) -> list[str]:
    """The port's speed against the arms that run the mode without it (check.json timing)."""
    t = r.get("timing")
    if r["kind"] not in ("mode", "ability"):
        return []
    if not t:
        return ["  - speed: not measured (no timed runs in this check)"]
    if t.get("absent"):
        return [f"  - speed: not measured -- {t['absent']}"]
    arms = t.get("arms") or {}
    label = {"port": "the port", "reference": "the reference arm",
             "served_mode": "the served mode it extends (framework before the port)"}  # fmt: skip
    out = [f"  - speed, {t.get('steps')} steps, median of {t.get('repeat')} timed requests "
           "after a warm-up, model load not counted:"]  # fmt: skip
    for name, arm in arms.items():
        if arm.get("ok"):
            extra = f"; {arm['settings']}" if arm.get("settings") else ""
            out.append(f"    - {label.get(name, name)}: {arm['median_s']:.1f} s{extra}")
        else:
            out.append(f"    - {label.get(name, name)}: NOT MEASURED -- {arm.get('why')}")
    for name, ratio in (t.get("vs_reference") or {}).items():
        if name != "port":
            out.append(f"    - **{label.get(name, name)} vs reference: {ratio:.2f}x**")
    if t.get("port_vs_reference") is not None:
        out.append(
            f"    - **port vs reference: {t['port_vs_reference']:.2f}x** (>1: the port is faster)"
        )
    if t.get("port_vs_served_mode") is not None:
        out.append(f"    - port vs the served mode: {t['port_vs_served_mode']:.2f}x (what the new "
                   "mode costs beside the old one, not a speed-up)")  # fmt: skip
    return out


def _md(rec: dict) -> str:
    out = [f"# Outcome: {rec['model']} on {rec['framework']}", ""]
    code = rec["exit_code"]
    # None: written afterwards (x-forge port-time) for a run older than these files, whose
    # own end was never recorded -- not a stop.
    status = ("finished" if code == 0 else "status not recorded (a run older than OUTCOME.md)"
              if code is None else f"stopped (exit {code})")  # fmt: skip
    out.append(f"Run: {status} -- {rec['run_dir']}")
    out.append("")
    out.append("## Mode")
    if rec["mode"]:
        state = rec["mode_state"]
        served = {"served": "the framework serves it", "absent": "the framework does not "
                  "serve it", "partial": "the framework serves part of it",
                  "fallback": "the framework runs it only through its fallback library"}.get(state, state)  # fmt: skip
        out.append(f"- {rec['mode']}" + (f" -- {served}" if served else ""))
        if rec.get("mode_description"):
            out.append(f"  - {rec['mode_description']}")
    elif rec["modes_listed"]:
        out.append("- none named: the modes that fit are listed in modes.txt; run again with "
                   '--mode "<name>"')  # fmt: skip
    elif code is None and rec["ported"]:
        out.append("- not recorded (a run older than mode.json): see port/prompt.md")
    else:
        out.append("- the framework's default mode (no mode sweep in this run)")
    out += ["", "## What was missing"]
    if not rec["missing"]:
        out.append("- nothing found missing" + ("" if rec["captured"] else
                   " (but the run stopped before the capture, so this is not established)"))  # fmt: skip
    for m in rec["missing"]:
        text = KIND_TEXT.get(str(m["kind"]), f"missing {m['kind']}")
        what = f": **{m['what']}**" if m.get("what") else ""
        out.append(f"- {text}{what}" + (f" -- {m['reason']}" if m.get("reason") else ""))
    if rec.get("does_not_fit"):
        out.append(f"- the model does not fit this machine: {rec['does_not_fit']}")
    out += ["", "## What was ported"]
    if not rec["ported"]:
        out.append("- nothing")
    for r in rec["ported"]:
        out.append(f"- {r['what'] or r['kind']} ({Path(r['dir']).name}/): **{r['status']}**")
        if r["repo"]:
            files = r["files"]
            out.append(f"  - {r['repo']} at {str(r['base'])[:12]}, {len(files)} file(s)"
                       + (f": {r['patch']}" if r.get("patch") else ""))  # fmt: skip
        if "input_is_read" in r and r["input_is_read"] is not None:
            out.append("  - its inputs change the output (weak check): "
                       + ("yes" if r["input_is_read"] else "NO"))  # fmt: skip
        if r.get("compare"):
            c = r["compare"]
            out.append(
                f"  - compared with {c['against']}: {c['verdict']}"
                + (f" (excused: {c['excused']})" if c.get("excused") else "")
            )
            if c.get("precision"):
                mine, theirs = (", ".join(f"{k} {v}" for k, v in (x or {}).items())
                                for x in c["precision"])  # fmt: skip
                out.append(f"  - precision differs: the port ran {mine}, the reference {theirs}")
            if c.get("no_baseline"):
                out.append(f"  - no baseline ran, so the fixed limits alone judged it: "
                           f"{c['no_baseline'][:300]}")  # fmt: skip
        if r.get("unjudged"):
            out.append(f"  - nothing could judge it: {r['unjudged']}")
        if r.get("judge_notes"):
            out.append(f"  - the judge: {r['judge_notes']}")
        for d in r.get("diagnoses") or []:
            nums = ", ".join(f"{k} {v}" for k, v in ((d.get("deciding") or {}).get("numbers")
                                                    or {}).items())  # fmt: skip
            out.append(f"  - diagnosis round {d['round']}: {d['verdict']}"
                       + (f" -- refused: {'; '.join(d['refused'])}" if d["refused"] else "")
                       + (f" -- cause {d['cause']} ({_CAUSES.get(str(d['cause']), '?')})"
                          if d.get("cause") else "")
                       + (f", at {d['where']}" if d.get("where") else "")
                       + (f": {d['why']}" if d.get("why") else "")
                       + (f" (deciding test: {nums})" if nums else ""))  # fmt: skip
        out += _speed_lines(r)
    out += ["", "## Captured", f"- {'yes' if rec['captured'] else 'no'}"]
    if rec.get("kernels") is not None:
        out += ["", "## Optimized kernels"]
        if not rec["kernels"]:
            out.append("- none ran")
        for k in rec["kernels"]:
            sp = f"{k['speedup']:.3f}x" if isinstance(k.get("speedup"), (int, float)) else "-"
            out.append(f"- {k['kernel']}: {k['outcome']}, {sp}"
                       + (f", patch {k['patch']}" if k.get("patch") else ""))  # fmt: skip
    if rec.get("model_speedup") is not None:
        out += ["", "## Whole model", f"- {rec['model_speedup']:.3f}x (prove/compare.md)"]
    return "\n".join(out) + "\n"


def write(run_dir: Path, a=None, code: int | None = None) -> Path | None:
    """Write OUTCOME.md and outcome.json into run_dir; the .md path, or None."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return None
    rec = collect(run_dir, a, code)
    (run_dir / "outcome.json").write_text(json.dumps(rec, indent=1) + "\n")
    path = run_dir / "OUTCOME.md"
    path.write_text(_md(rec))
    return path
