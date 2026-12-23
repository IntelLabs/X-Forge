"""``patch check``: the gate on a patch an agent wrote to make a framework run a model (an
architecture or op it lacks). The agent writes, builds and debugs the patch; this decides.

<dir>/patch.json: {"python": <the patched stack's interpreter>, "repo": <clone under --repos,
patch committed on top of "base">, "base": <commit>, "package": <the module it patches>}.
<dir>/generate.sh: runs the model under $FRAMEWORK_PYTHON, greedy, on
``x_forge.frontend.profile.token_ids(vocab, $BATCH, $INPUT_LEN, $PROMPT_FILE)``, generating
$OUTPUT_LEN tokens, and writes $OUT/tokens.json ([[generated ids], ...]). The check sets those:
the prompt is natural text (the run's --prompt-file, else PROMPT below), never the run's
synthetic ids -- on those every next-token distribution is flat, so near-ties decide tokens and
a correct quantized patch fails at random; OUTPUT_LEN is the tokens it scores.

Checks, in order: the patch is git's own diff of base..HEAD and applies to a fresh clone at
base; the patched package imports from outside the framework's venv; then each of generate.sh's
first --min-match tokens of every sequence is within --tolerance nat of the best token of a
Hugging Face transformers reference fed the same prefix (teacher forcing: one forward per
sequence, on the run's device -- the GPU, or the host when the run is on it -- in --precision,
bf16 unless the run declares another) -- under patch.json's "reference_python" (the
agent's, when the framework's transformers cannot load the model), else --reference-python,
else the framework's interpreter. A sequence that fails there is judged again, all its positions,
in float32 (on the GPU, or the CPU when it does not fit there), over DRAWS forwards: one
clean, the others with the embeddings perturbed by a seeded 1e-6 relative noise. A model
that quantizes activations on the fly is ill-conditioned (rounding steps turn that noise into
nats at some positions), so any two correct implementations disagree there: a token fails
when its smallest gap over the draws exceeds the tolerance plus their spread, and a sequence
where more than one token in eight passes only within that spread is too unstable to judge,
a FAIL. A stable model has no spread: the tolerance alone. If the float32 pass fails, the first
verdict stands. The agent owns that environment; the scoring and precision are fixed here.
generate.sh runs the checkpoint at its own precision: the gate judges the port. With
--quantization (the run's, when it declares one), generate.sh runs once more with
X_FORGE_QUANTIZATION set and the same reference scores those tokens too; that is recorded
in check.json's "quantized" and PR.md, a fact for whoever chose the quantization, never a
failure -- unless --quantized-gate dequantized: a framework that quantizes the weights itself
names what they decode to, and its quantized tokens are gated against the original model
holding those (scored in float32), the same tokens against the checkpoint reported beside.
Exit 0 passes.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from x_forge.procs import scrubbed

PROMPT = Path(__file__).with_name("patch_prompt.txt")  # plain English prose, any tokenizer
DRAWS = 8  # float32 forwards of a sequence the first pass fails: one clean, the rest perturbed


def _steps(work: Path, python: str, meta: dict, args, prompt: str) -> dict:
    """The engine's first forward on the check's prompt, step by step (``XF_DUMP``), against
    the reference model's module each step names, in float32: every step's relative error, in
    the order the steps ran, and the worst. Reported, never gated."""
    from x_forge.claude.render import render

    with tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as dump:
        gen = subprocess.run(["bash", str(work / "generate.sh")], cwd=work, capture_output=True,
                             text=True, env=_env(FRAMEWORK_PYTHON=python, OUT=out, BATCH="1",
                                                 OUTPUT_LEN="1", PROMPT_FILE=prompt,
                                                 INPUT_LEN=str(args.input_len), XF_DUMP=dump))  # fmt: skip
        if gen.returncode != 0 or not (Path(dump) / "index.jsonl").is_file():
            return {"error": f"generate.sh with XF_DUMP wrote no step dump (exit {gen.returncode}): "
                    f"{gen.stderr.strip()[-300:]}"}  # fmt: skip
        ref = subprocess.run([meta.get("reference_python") or args.reference_python or
                              args.framework_python, "-c", render("patch-steps.py.j2"), args.model, dump, prompt,
                              str(args.input_len), "1" if args.trust_remote_code or
                              meta.get("trust_remote_code") else "0"],
                             capture_output=True, text=True, env=_env())  # fmt: skip
    if ref.returncode != 0:
        return {"error": f"the reference failed: {ref.stderr.strip()[-300:]}"}
    rows = json.loads(ref.stdout.strip().splitlines()[-1])
    scored = [r for r in rows if "rel_err" in r]
    worst = max(scored, key=lambda r: r["rel_err"], default=None)
    return {"steps": rows, "worst": worst}


def _native(work: Path, python: str, out: Path) -> tuple[subprocess.CompletedProcess, float]:
    """generate.sh again, with the framework's own plain-torch path instead of the new op.

    ``X_FORGE_NATIVE=1`` asks generate.sh for the framework's own plain path for the op (the
    switch it offers, which the patch agent finds): the same build, weights, seed and
    precision, with the patched kernels unused. So the comparison differs in one thing only -- who runs the op -- which is what a
    reference has to do. The two wall times are the patch's worth: the op gain.
    """
    t0 = time.perf_counter()
    run = subprocess.run(["bash", str(work / "generate.sh")], cwd=work, capture_output=True,
                         text=True, env=_env(FRAMEWORK_PYTHON=python, OUT=str(out),
                                             X_FORGE_NATIVE="1"))  # fmt: skip
    return run, time.perf_counter() - t0


def _withheld(work: Path, python: str, out: Path) -> tuple[subprocess.CompletedProcess, float]:
    """generate.sh again, with the ability's new input withheld.

    An ability the framework never served has no path that could run it before the patch, so
    ``X_FORGE_NATIVE=1`` has nothing to name and there is no reference run to compare
    against. What can still be established is that the new input reaches the model:
    ``X_FORGE_CONDITION=0`` asks generate.sh for the same run without it, and the artifacts
    must then differ. They differ for any patch that reads the input at all -- so this
    catches an input that is accepted and dropped, which is the failure that otherwise passes
    every structural check, and it does NOT establish that the input is read *correctly*.
    """
    t0 = time.perf_counter()
    run = subprocess.run(["bash", str(work / "generate.sh")], cwd=work, capture_output=True,
                         text=True, env=_env(FRAMEWORK_PYTHON=python, OUT=str(out),
                                             X_FORGE_CONDITION="0"))  # fmt: skip
    return run, time.perf_counter() - t0


# What each output kind leaves in $OUT. A port asked for audio and video that writes only
# frames passes every other check -- the comparisons skip a stage whose artifact is absent --
# so the kinds asked for are checked as present, before anything is compared.
OUTPUT_ARTIFACTS = {
    "image": ("output.png", "raw_image.png", "raw/output.png"),
    "video": ("frames/*.npy", "raw/frames/*.npy", "output.mp4", "raw/output.mp4"),
    "audio": ("output.wav", "raw/output.wav"),
    "text": ("output.txt", "raw/output.txt"),
    "mask": ("mask.png", "raw/mask.png", "mask/*.npy", "raw/mask/*.npy"),
}


def _missing_outputs(out: Path, kinds: list[str]) -> list[str]:
    """The kinds asked for that ``out`` holds no artifact of."""
    gone = []
    for kind in kinds:
        patterns = OUTPUT_ARTIFACTS.get(kind)
        if patterns and not any(any(out.glob(p)) for p in patterns):
            gone.append(kind)
    return gone


def _png_size(p: Path) -> tuple[int, int] | None:
    """(height, width) from a PNG's header, without an image library."""
    head = p.read_bytes()[:24]
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    return int.from_bytes(head[20:24], "big"), int.from_bytes(head[16:20], "big")


def _made_shape(out: Path) -> dict:
    """What the run made: frames (video), height and width, read from its own artifacts.

    Only what can be read without new libraries: frames/*.npy (one (H, W, C) array per frame)
    and a PNG header. An output that is only an .mp4 gives nothing here, and is not judged.
    """
    import numpy as np

    for pattern in ("frames/*.npy", "raw/frames/*.npy"):
        files = sorted(out.glob(pattern))
        if files:
            a = np.load(files[0], mmap_mode="r")
            shape = a.shape[-3:-1] if a.ndim >= 3 and a.shape[-1] in (1, 3, 4) else a.shape[-2:]
            return {"frames": len(files), "height": int(shape[0]), "width": int(shape[1]),
                    "from": pattern}  # fmt: skip
    for name in OUTPUT_ARTIFACTS["image"]:
        if (out / name).is_file() and (out / name).suffix == ".png":
            hw = _png_size(out / name)
            if hw:
                return {"height": hw[0], "width": hw[1], "from": name}
    return {}


# A model may round a setting to its own grid -- LTX wants 8k+1 frames, Wan 4k+1, sizes a
# multiple of 16 or 32 -- so a difference below one grid step is a rounding, not a dropped
# setting. 17 asked and 9 made is a whole step: the setting was never passed.
_ROUNDING = {"frames": 8, "height": 32, "width": 32}


def _settings_problems(args, out: Path, record: dict) -> list[str]:
    """The workload the user set (frames, height, width) against what the port made.

    A mode that can take the frame count, but is not given it, picks its own: the A2V port
    left num_frames out, the mode derived 9 frames from the audio length, and the run found
    out only after a two-hour capture, which then did not match the 17 asked for. The check
    run already wrote the output, so the setting is checked there, before anything else.
    """
    asked = {k: getattr(args, k, None) for k in ("frames", "height", "width")}
    asked = {k: v for k, v in asked.items() if v}
    if not asked:
        return []
    made = _made_shape(out)
    if "frames" not in made:
        asked.pop("frames", None)  # a still image or an .mp4 only: no frame count to read
    record["settings"] = {"asked": asked, "made": made}
    problems, rounded = [], []
    for k, want in asked.items():
        got = made.get(k)
        if got is None or got == want:
            continue
        if abs(got - want) < _ROUNDING[k]:
            rounded.append(f"{k} {want} -> {got}")
            continue
        problems.append(
            f"{k}: asked for {want}, the port made {got} ({made.get('from')}). generate.sh must "
            f"pass every setting the user gave to the mode, when the mode takes it -- not leave "
            f"it to the mode's default or let the mode derive it from an input"
        )
    record["settings"]["problems"] = problems
    if rounded:
        record["settings"]["rounded"] = rounded
    return problems


def _settings_the_mode_explains(record: dict, reference: dict) -> list[str]:
    """The setting problems that still stand once the reference's own output is known.

    A setting the port did not keep, where the reference made exactly what the port made,
    is the mode's own rule, not a port that dropped the setting: recorded, not failed."""
    rec = record.get("settings") or {}
    kept, explained = [], []
    for k, want in (rec.get("asked") or {}).items():
        got = (rec.get("made") or {}).get(k)
        if got is None or got == want or abs(got - want) < _ROUNDING[k]:
            continue
        if reference.get(k) == got:
            explained.append(f"{k}: asked {want}, the mode makes {got} (the reference too)")
        else:
            kept.append(k)
    if explained:
        rec["explained_by_the_mode"] = explained
    return [p for p in rec.get("problems") or [] if p.split(":", 1)[0] in kept]


def _sound_problems(out: Path, record: dict) -> list[str]:
    """What is wrong with the port's sound on its own, before any compare.

    Every compare is one run against another, so a port whose sound is silent passes beside
    a reference or a withheld run that is silent too -- and in the weak check a silent port
    beside a sounding withheld run even reads as "the input is read". So the sound is judged
    once by itself: a real rate, one or two channels, some length, not silent.
    """
    from x_forge.frontend import quality

    wav = next((out / p for p in OUTPUT_ARTIFACTS["audio"] if (out / p).is_file()), None)
    if wav is None:
        return []
    facts = quality.audio_sanity(wav)
    record["sound"] = facts
    return [f"the port's sound ({wav.name}): {p}" for p in facts["problems"]]


def _by_conditioning(work: Path, python: str, patched: Path, record: dict,
                     same_process: Path | None = None) -> list[str]:  # fmt: skip
    """Judge an ability patch by whether withholding its input changes the output.

    ``same_process``: where the patched run already wrote the withheld run, from the model it
    had loaded (X_FORGE_CONDITION_OUT). Loading the model is most of a short check run --
    the second load was 127 s and 220 s of the two A2V checks -- so a generate.sh that does
    both in one process saves it. One that does not gets the separate run, as before.
    """
    from x_forge.frontend import quality

    with tempfile.TemporaryDirectory() as tmp:
        off = Path(tmp)
        if same_process is not None and any(same_process.iterdir()):
            off = same_process
            record["withheld"] = "same process as the patched run (the model loaded once)"
        else:
            withheld, withheld_s = _withheld(work, python, off)
            record["withheld_s"] = round(withheld_s, 1)
            record["withheld"] = (
                "a separate run (generate.sh does not honour X_FORGE_CONDITION_OUT)"
            )
            if withheld.returncode != 0:
                return [
                    "the run with the ability's input withheld (X_FORGE_CONDITION=0) failed, "
                    f"so nothing establishes that the input is read: "
                    f"{withheld.stderr.strip()[-400:]}. generate.sh must honour "
                    "X_FORGE_CONDITION=0 by running the same workload without the new input"
                ]
        judged = quality.quality(work, {"A": [off], "B": [patched]},
                                 {"A": [off], "B": [patched]})  # fmt: skip
        record["quality"] = judged
        if judged["verdict"] == "absent":
            return [
                "generate.sh saved nothing the check can compare. Write the prompt embedding, "
                "the step-1 and final latents and the picture (or the frames) into $OUT, with "
                "the names the patch prompt lists"
            ]
        # Here a *match* is the failure: the ability's input made no difference to the model,
        # so the patch accepts it and drops it. The sense of the comparison is inverted
        # against every other arm, which is why this is its own function and not a flag.
        # "identical" is the strongest form of the failure -- the input reached nothing at
        # all -- and was let through: only "pass" (equal within rounding) failed, so a port
        # that dropped its input completely passed and one that dropped it nearly was caught.
        if judged["verdict"] in ("pass", "identical"):
            record["reference"] = "the same run with the input withheld (unchanged: FAIL)"
            return [
                "withholding the ability's input (X_FORGE_CONDITION=0) changed nothing in the "
                "artifacts, stage for stage: the patch takes the input and does not condition "
                "on it. Check that it reaches the model, not only the request"
            ]
        record["reference"] = (
            "the same run with the input withheld (differs, as it must: the input is read; "
            "whether it is read correctly is not established here)"
        )
        return []


def _stage_values(judged: dict) -> dict[str, tuple[str, float]]:
    """{stage: (metric, worst value)} of one compare: how far B sits from A at each stage."""
    out = {}
    for st in (judged or {}).get("stages") or []:
        metric = st.get("metric")
        if st.get("verdict") == "identical":
            out[st["stage"]] = (metric, 0.0 if metric == "rel" else float("inf"))
            continue
        vals = [r["ab"][metric] for r in st.get("b") or []
                if r.get("ab", {}).get(metric) is not None]  # fmt: skip
        if vals:
            # float(): the compare's values are numpy scalars, and a numpy bool made from them
            # is not JSON -- check.json failed to write after a 2.5 h SGLang A2V port.
            out[st["stage"]] = (metric, float(max(vals) if metric == "rel" else min(vals)))
    return out


def _noise(*judged: dict) -> dict[str, float]:
    """{stage: the widest run-to-run spread of a reference arm}, over the compares given.

    Each compare's A side is a reference run several times (same code, same seed); its spread
    is how far the later runs sit from the first. "rel": the largest; "psnr": the lowest. A
    stage whose runs were all identical has no entry: it has no noise.
    """
    out: dict[str, float] = {}
    for record in judged:
        for st in (record or {}).get("stages") or []:
            v = st.get("a_spread_ab")
            if v is None or (st.get("metric") == "psnr" and v == float("inf")):
                continue
            v, name = float(v), st["stage"]
            if name not in out:
                out[name] = v
            else:
                out[name] = max(out[name], v) if st.get("metric") == "rel" else min(out[name], v)
    return out


def _allowance(metric: str, theirs: float, slack: float, noise: float | None) -> float:
    """How far the port may sit from its reference: the framework's own gap times the margin,
    plus the measured noise. Errors add as squared errors, so a PSNR goes through its linear
    form: 10^(-dB/10) is the squared error over the squared peak."""
    if metric == "rel":
        return theirs * slack + (noise or 0.0)
    lin = 10 ** (-theirs / 10) * slack if theirs != float("inf") else 0.0
    lin += 10 ** (-noise / 10) if noise is not None else 0.0
    return float("inf") if lin == 0.0 else -10 * math.log10(lin)


def _baseline_modes(args) -> list[str]:
    """``--baseline-mode`` as a list, best first, each once (one string still accepted)."""
    given = getattr(args, "baseline_mode", None) or []
    given = [given] if isinstance(given, str) else list(given)
    return list(dict.fromkeys(str(m) for m in given if m))


def _baseline_runs(work: Path, root: Path, mode: str, pre: str, python: str,
                   repeat: int) -> dict:  # fmt: skip
    """``mode`` on the framework before the port and on the reference, ``repeat`` times each:
    {"dirs": {arm: [out dirs]}, "run_s": {arm: first run's seconds}}, or {"why": ...}."""
    dirs: dict[str, list[Path]] = {"framework": [], "reference": []}
    runs: dict[str, float] = {}
    for name, py, extra in (("framework", pre, {}),
                            ("reference", python, {"X_FORGE_NATIVE": "1"})):  # fmt: skip
        for i in range(repeat):
            out = root / f"{name}{i}"
            out.mkdir(parents=True)
            t0 = time.perf_counter()
            done = subprocess.run(["bash", str(work / "generate.sh")], cwd=work,
                                  capture_output=True, text=True,
                                  env=_env(FRAMEWORK_PYTHON=py, OUT=str(out), X_FORGE_BASELINE="1",
                                           X_FORGE_BASELINE_MODE=mode, **extra))  # fmt: skip
            runs.setdefault(name, round(time.perf_counter() - t0, 1))
            if done.returncode != 0:
                return {"why": f"the {name} run failed: {done.stderr.strip()[-300:]}"}
            dirs[name].append(out)
    return {"dirs": dirs, "run_s": runs}


def _baseline(args, work: Path, python: str, port_vs_ref: dict, record: dict) -> list[str]:
    """Is the port further from the reference than the framework already was?

    The strong check compares the port with the model's own code. But the framework itself
    often differs from that code before any port -- another fp8, another stage -- and then
    every such gap looks like a port defect, or is waved through as "pre-existing" on an
    agent's word. LTX-2.5's two-stage pipeline is the case that showed it: stage 2 sits 0.099
    off the official step of 0.193 with or without the audio-to-video port, and the
    validator's own control used the *patched* pipeline with the sound off, so it could not
    have told the two apart.

    So the framework as it stood before this port (``--framework-python``: the stack the port
    was built on, which may hold earlier patches of the same run) runs the nearest mode it
    already serves (X_FORGE_BASELINE=1), and the reference runs that same mode
    (X_FORGE_BASELINE=1 X_FORGE_NATIVE=1). The rule, stage by stage: the port may sit no
    further from its reference than the framework sits from its own, plus the compare's usual
    margin -- or the stage's own pass limit, where that allows more. Returns the stages where
    it is worse; an empty list excuses what the strong check
    flagged, because the framework already had it.
    """
    from x_forge.frontend import quality

    modes = _baseline_modes(args)
    if not modes:
        record["baseline"] = {"ran": False, "why": "no served mode this ability extends was named"}
        return []
    pre = getattr(args, "framework_python", None) or python
    repeat = max(1, int(getattr(args, "check_repeat", 1) or 1))
    # Each candidate in turn, best first: a served mode the sweep could name may still not run
    # on this card (LTX-2.5's distilled pipeline: its vocoder fails under XPU autocast), and
    # one that cannot run says nothing about the port. The first that runs on both arms is the
    # baseline; the ones before it are recorded with why they did not run.
    tried: list[dict] = []
    with tempfile.TemporaryDirectory() as root:
        for mode in modes:
            got = _baseline_runs(work, Path(root) / f"m{len(tried)}", mode, pre, python, repeat)
            if "why" in got:
                tried.append({"mode": mode, "why": got["why"]})
                continue
            pair = {"A": got["dirs"]["reference"], "B": got["dirs"]["framework"]}
            base = quality.quality(work, pair, pair)
            runs = got["run_s"]
            break
        else:
            record["baseline"] = {
                "ran": False, "mode": modes[0], "tried": tried,
                "why": "no served mode ran on both arms: "
                + "; ".join(f"{t['mode']}: {t['why']}" for t in tried),
            }  # fmt: skip
            return []
    have, ours = _stage_values(base), _stage_values(port_vs_ref)
    # The run-to-run noise: how far each reference strays from its own first run, same code and
    # seed (0 where the arm is exact). Dub-It's sound moved 1-2 dB between two judge runs; a
    # fixed 10% cannot tell that from a defect, the spread measured here can.
    noise = _noise(base, port_vs_ref)
    roles = {st["stage"]: st.get("role", "") for st in (port_vs_ref or {}).get("stages") or []}
    slack = 1 + quality.MARGIN
    # The stage's own pass limit is a floor under the allowance. A framework that is all but
    # exact (Dub-It's served mode sat 4.8e-7 off the official step) leaves a port that is
    # 9.5e-7 off -- a thousand times inside the pass limit -- no room at all; "no worse than
    # the framework" is for a framework that is already off, not a demand for its last digit.
    passing = {st[0]: st[5] for st in quality._STAGES}
    worse, compared = [], {}
    for stage, (metric, mine) in ours.items():
        if stage not in have:
            continue
        theirs = have[stage][1]
        allowed = _allowance(metric, theirs, slack, noise.get(stage))
        if stage in passing:
            limit = passing[stage]
            allowed = max(allowed, limit) if metric == "rel" else min(allowed, limit)
        bad = bool(mine > allowed if metric == "rel" else mine < allowed)
        compared[stage] = {"metric": metric, "port": mine, "framework": theirs,
                           "noise": noise.get(stage), "allowed": allowed, "worse": bad}  # fmt: skip
        if roles.get(stage) == "record":
            continue  # written down (the audio waveform), never a reason to fail
        if bad:
            worse.append(f"{stage}: the port is {mine:.4g} {metric} from the reference, the "
                         f"framework already {theirs:.4g} -- worse by more than the margin, and "
                         f"outside the stage's pass limit (allowed {allowed:.4g})")  # fmt: skip
    record["baseline"] = {"ran": True, "mode": mode, "framework_python": pre, "tried": tried,
                          "stages": compared, "run_s": runs, "repeat": repeat,
                          "verdict": "worse" if worse else "no worse than the framework"}  # fmt: skip
    return worse


def _excusable(judged: dict | None, compared: dict) -> bool:
    """Whether a baseline that ran no worse may excuse what the strong check flagged.

    Only a distance the compare measured, in a stage the baseline compared too: not a stage
    the baseline has no value for (its served mode saved no such output), not one with no
    number to hold against the framework's (another shape, a NaN), and not a strong check
    that never compared (a run that failed, nothing saved)."""
    flagged = [
        s for s in (judged or {}).get("stages") or []
        if s.get("role") != "record" and (s.get("catastrophe") or (
            "gate" in str(s.get("role")) and s.get("verdict") in ("fail", "inconclusive", "warn")))
    ]  # fmt: skip

    def measured(stage) -> bool:
        port = (compared.get(stage) or {}).get("port")
        return isinstance(port, (int, float)) and not math.isnan(port)

    return bool(flagged) and all(measured(s.get("stage")) for s in flagged)


def _timed(work: Path, py: str, steps: int, repeat: int, **arm_env) -> dict:
    """One arm's speed run (generate.sh with X_FORGE_TIMED=1): its timing.json, or why not."""
    import statistics

    with tempfile.TemporaryDirectory() as out:
        t0 = time.perf_counter()
        done = subprocess.run(["bash", str(work / "generate.sh")], cwd=work,
                              capture_output=True, text=True,
                              env=_env(FRAMEWORK_PYTHON=py, OUT=out, X_FORGE_TIMED="1",
                                       X_FORGE_TIMED_STEPS=str(steps),
                                       X_FORGE_TIMED_REPEAT=str(repeat), **arm_env))  # fmt: skip
        wall = round(time.perf_counter() - t0, 1)
        if done.returncode != 0:
            return {"ok": False, "wall_s": wall,
                    "why": f"exit {done.returncode}: {done.stderr.strip()[-300:]}"}  # fmt: skip
        try:
            got = json.loads((Path(out) / "timing.json").read_text())
        except (OSError, ValueError):
            return {"ok": False, "wall_s": wall, "why": "generate.sh wrote no timing.json"}
    reqs = [float(x) for x in got.get("requests_s") or [] if isinstance(x, (int, float))]
    if not reqs:
        return {"ok": False, "wall_s": wall, "why": "timing.json holds no timed request"}
    return {"ok": True, "wall_s": wall, "median_s": round(statistics.median(reqs), 3),
            "requests_s": reqs, "load_s": got.get("load_s"), "steps": got.get("steps"),
            "settings": got.get("settings"),
            "shape": {k: got.get(k) for k in ("frames", "height", "width", "precision")}}  # fmt: skip


def _timing(args, work: Path, python: str, record: dict, extra: dict | None = None) -> None:
    """How fast the port runs the mode, against what could run it without the port.

    The check runs are 1 step and load-dominated, so their wall times say nothing about speed.
    This runs each arm at the mode's own step count, the model loaded once, a warm-up first,
    and compares the median timed request: the port against the reference arm (the model's
    own code or the fallback -- what a user runs today for this mode), and against the
    served mode it extends under the framework before the port (what the new mode costs
    beside the one already there). Report only: a slow port is still a correct one.
    """
    steps = getattr(args, "timed_steps", None)
    if not steps:
        return
    repeat = max(1, int(getattr(args, "timed_repeat", 2) or 2))
    arms = {"port": _timed(work, python, steps, repeat)}
    if getattr(args, "reference_arm", None):
        arms["reference"] = _timed(work, python, steps, repeat, X_FORGE_NATIVE="1")
    # The served mode that was the baseline (the first that ran), else the first named.
    base = record.get("baseline") or {}
    served = base.get("mode") if base.get("ran") else None
    served = served or next(iter(_baseline_modes(args)), None)
    if served:
        pre = getattr(args, "framework_python", None) or python
        arms["served_mode"] = _timed(work, pre, steps, repeat, X_FORGE_BASELINE="1",
                                     X_FORGE_BASELINE_MODE=served)  # fmt: skip
    # Further builds of the same port (``extra``: name -> interpreter), e.g. the port with an
    # optimized kernel under it: each timed on the port's own path, like "port".
    for name, py in (extra or {}).items():
        arms[name] = _timed(work, py, steps, repeat)
    out = {"steps": steps, "repeat": repeat, "arms": arms}
    port = arms["port"].get("median_s")
    for name, key in (("reference", "port_vs_reference"), ("served_mode", "port_vs_served_mode")):
        other = arms.get(name, {}).get("median_s")
        if port and other:
            out[key] = round(other / port, 3)  # >1: the port is faster
    ref = arms.get("reference", {}).get("median_s")
    vs = {n: round(ref / a["median_s"], 3) for n, a in arms.items()
          if n not in ("reference", "served_mode") and ref and a.get("median_s")}  # fmt: skip
    if vs:
        out["vs_reference"] = vs  # every build of the port against the reference, >1 faster
    record["timing"] = out


def _ability(args, work: Path, python: str, out: Path, cond: Path, record: dict) -> list[str]:
    """Both checks of an ability port, each recorded under its own name.

    The weak check (withhold the input, the output must change) runs on every port: it is
    the only one always possible, and it alone catches a port that takes its input and
    drops it. The strong one -- the same run on what can already run this mode, the
    model's own implementation or the framework's fallback -- runs when the port says such
    an arm exists. Both used to be written to the same ``check.json`` by two calls, and the
    second, weak-only call erased the first: the A2V port was compared with the official
    code and its record said only "the input is read".
    """
    problems = []
    want = [k for k in (getattr(args, "outputs", None) or []) if k]
    gone = _missing_outputs(out, want)
    record["outputs"] = {"asked": want, "missing": gone}
    if gone:
        problems.append(
            f"asked for {', '.join(want)} and generate.sh wrote no {', '.join(gone)}: "
            + "; ".join(f"{k} is one of {', '.join(OUTPUT_ARTIFACTS[k])}" for k in gone)
        )
    settings = _settings_problems(args, out, record)
    problems += settings
    problems += _sound_problems(out, record)

    weak = {}
    problems += _by_conditioning(work, python, out, weak, cond)
    record["conditioning"] = {
        "verdict": (weak.get("quality") or {}).get("verdict"),
        "reference": weak.get("reference"), "withheld": weak.get("withheld"),
        "withheld_s": weak.get("withheld_s"),
    }  # fmt: skip
    record["quality"] = weak.get("quality")
    record["reference"] = weak.get("reference")

    arm = getattr(args, "reference_arm", None)
    if not arm:
        if getattr(args, "reference_unavailable", None):
            _unvalidated(args, record, "no arm could run this mode")
        # The weak check shows the input is read, never that it is read correctly: with no
        # arm to compare against, nothing validated the port, reason given or not.
        record["validated"] = False
        if not problems:
            _timing(args, work, python, record)  # the port alone, and the served mode if any
        return problems
    strong = {"patched_s": record.get("patched_s")}
    found = _by_native(work, python, out, strong, getattr(args, "margin", None), missing="ability",
                       repeat=max(1, int(getattr(args, "check_repeat", 1) or 1)))  # fmt: skip
    # A mode that makes its own count from the one asked (an upsampler in time: 17 frames in,
    # 33 out) is not a port that ignored the setting, when the reference made the same count.
    kept = _settings_the_mode_explains(record, strong.get("reference_made") or {})
    problems = [p for p in problems if p not in settings or p in kept]
    # The baseline only excuses: a gap the strong check flags passes when the framework's own
    # served mode is as far from the reference. It never fails a port the strong check
    # passed -- a framework that is all but exact is no reason to fail a port inside the
    # limits. A strong failure that nothing excuses (no baseline ran, or the port is worse
    # than the framework) is the one the numbers alone cannot judge: rounding or a defect.
    # The run hands that to the diagnose step ("diagnosable").
    worse = _baseline(args, work, python, strong.get("quality") or {}, record)
    base = record.get("baseline") or {}
    excusable = base.get("ran") and not worse and _excusable(strong.get("quality"),
                                                              base.get("stages") or {})
    if found and excusable:
        record["baseline"]["excused"] = found
        found = []
    elif found and base.get("ran") and not worse:
        record["baseline"]["not_excused"] = (
            "the baseline did not measure what the strong check flagged (a stage it has no "
            "value for, another shape or a NaN, or a run that failed)"
        )
    elif found:
        found = found + worse
    elif worse:
        record["baseline"]["ignored"] = (
            "the strong check passed: the baseline can excuse a gap, never fail a port"
        )
    # The diagnose step takes what the fixed limits cannot settle: a strong failure, or a
    # warn, that no baseline excuses. Not a reference that did not run (no distance: the
    # judge fixes the arm), not an exact failure (an output missing, a setting ignored).
    verdict = (strong.get("quality") or {}).get("verdict")
    warned = verdict == "warn"
    excused = bool(record.get("baseline", {}).get("excused")) or (warned and excusable)
    record["reference_failed"] = bool(strong.get("reference_failed"))
    # Only a distance the compare measured is diagnosed: a run that failed (a repeat of the
    # port) or saved nothing comparable has no gap to find the cause of.
    measured = verdict in ("fail", "inconclusive", "warn")
    record["diagnosable"] = (bool(found) or (warned and not excused)) and not problems and (
        not record["reference_failed"]) and measured  # fmt: skip
    record["needs_diagnosis"] = record["diagnosable"] and not found
    record["official"] = {
        "arm": arm, "verdict": (strong.get("quality") or {}).get("verdict"),
        "native_s": strong.get("native_s"), "quality": strong.get("quality"),
        "problems": found, "precision": strong.get("precision"),
        "inspect": strong.get("inspect"),
    }  # fmt: skip
    record["native_s"] = strong.get("native_s")
    record["validated"] = not found
    record["reference"] = (f"{arm} ({record['official']['verdict']}); and the same run with "
                           f"the input withheld ({record['conditioning']['verdict']})")  # fmt: skip
    if not problems and not found:
        _timing(args, work, python, record)
    return problems + found


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def _env(**extra) -> dict:
    src = str(Path(__file__).resolve().parents[2])  # this package, for profile.token_ids
    env = scrubbed(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH")) if p)
    return {**env, **extra}


def _arm_precision(out: Path) -> dict | None:
    """What an arm says it ran at ($OUT/arm.json: precision, weights), or None."""
    try:
        got = json.loads((Path(out) / "arm.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(got, dict):
        return None
    return {k: str(got[k]) for k in ("precision", "weights") if got.get(k) is not None} or None


def _precision_record(port: Path, ref: Path) -> dict:
    """The port's and the reference's precision, as each arm recorded it, and whether they
    match. A reference at another precision differs from the port by that precision's error
    as well, so a reader of the verdict has to know; "match" is None when an arm said
    nothing."""
    mine, theirs = _arm_precision(port), _arm_precision(ref)
    match = None if mine is None or theirs is None else mine == theirs
    return {"port": mine, "reference": theirs, "match": match}


def _by_native(work: Path, python: str, patched: Path, record: dict,
               margin: float | None = None, into: Path | None = None, missing: str = "op",
               repeat: int = 1) -> list[str]:  # fmt: skip
    """Judge an image or video patch against what could already run the model.

    Writes ``quality.json`` into ``into``, else beside the patch: the artifacts generate.sh saved (the prompt
    embedding, the step-1 and final latents, the picture or the frames), stage by stage. The
    gate is the earliest stage present, since the sampling loop amplifies a difference the
    further down you look. ``check_ratio`` is the two wall times of that pair -- load-dominated, not a speed figure.
    """
    from x_forge.frontend import quality

    with tempfile.TemporaryDirectory() as nat, tempfile.TemporaryDirectory() as more:
        native, native_s = _native(work, python, Path(nat))
        record["native_s"] = round(native_s, 1)
        if native.returncode != 0:
            # The reference did not run: no distance was measured, so this goes back to the
            # judge that built the arm, not to the diagnose step.
            record["reference_failed"] = True
            return [
                "the native run (X_FORGE_NATIVE=1: what could already run this model) "
                f"failed, so the patch has no reference: {native.stderr.strip()[-400:]}. "
                "generate.sh must honour X_FORGE_NATIVE"
            ]
        # Repeats: the reference again, which gives its run-to-run spread (the noise floor the
        # compare and the baseline rule allow), and the port again, whose worst run is judged.
        nats, ports = [Path(nat)], [patched]
        for i in range(1, max(1, repeat)):
            for arm, env, runs in (("reference", {"X_FORGE_NATIVE": "1"}, nats),
                                   ("port", {}, ports)):  # fmt: skip
                d = Path(more) / f"{arm}{i}"
                d.mkdir()
                again = subprocess.run(["bash", str(work / "generate.sh")], cwd=work,
                                       capture_output=True, text=True,
                                       env=_env(FRAMEWORK_PYTHON=python, OUT=str(d), **env))  # fmt: skip
                if again.returncode != 0:
                    record["reference_failed"] = arm == "reference"
                    return [f"repeat {i + 1} of the {arm} run failed: "
                            f"{again.stderr.strip()[-400:]}"]  # fmt: skip
                runs.append(d)
        record["repeat"] = len(nats)
        record["precision"] = _precision_record(patched, Path(nat))
        record["reference_made"] = _made_shape(Path(nat))
        # NOT an op gain, and no longer reported as one. Both wall times come from the
        # correctness run, which is X_FORGE_CHECK_STEPS steps (default 1) and includes
        # loading the model, so for a model that loads for 30 s and computes for 5 s the
        # ratio measures the load. Three runs reported such ratios as the patch's worth and
        # all three were meaningless: sglang-pixart-sigma 0.945, sglang-ltx23-distilled
        # 0.96, sglang-cogvideox-2b 1.038. A speed figure has to be a warm one at the
        # measured workload, which is what --prove does later, per workload.
        if record.get("patched_s"):
            record["check_ratio"] = round(native_s / record["patched_s"], 3)
        judged = quality.quality(into or work, {"A": nats, "B": ports}, {"A": nats, "B": ports},
                                 margin=quality.MARGIN if margin is None else margin)  # fmt: skip
        # What X_FORGE_NATIVE=1 actually ran depends on what was missing, so the record has
        # to say which: a patch that adds a whole architecture is referenced against the
        # framework's generic diffusers backend, not against a plain-torch path for an op
        # it does not have. Calling both "the plain-torch path" mislabelled the arm.
        arm = {"model": "the framework's diffusers backend",
               "ability": "the arm X_FORGE_NATIVE=1 runs (the model's own code or the fallback)"
               }.get(missing, "the framework's plain-torch path")  # fmt: skip
        record["reference"] = f"{arm} ({judged['verdict']})"
        record["quality"] = judged
        if judged["verdict"] not in ("pass", "identical", "absent"):
            # While both arms' outputs exist: what the diagnose step starts from.
            record["inspect"] = _inspect(ports, nats, (into or work) / "inspect", judged)
        if judged["verdict"] == "absent":
            return [
                "generate.sh saved nothing the check can compare. Write the prompt embedding, "
                "the step-1 and final latents and the picture (or the frames) into $OUT, with "
                "the names the patch prompt lists"
            ]
        if judged["verdict"] in ("fail", "inconclusive"):
            return [
                f"the patched output does not match {arm}: "
                + "; ".join(
                    f"{s['stage']} {s['verdict']} ({s['why']})"
                    for s in judged["stages"]
                    if s["verdict"] in ("fail", "inconclusive")
                )
            ]
    return []


def _inspect(ports: list[Path], nats: list[Path], into: Path, judged: dict) -> str | None:
    """inspect/ for a compare that did not pass: per output, where the gap is and its shape
    (summary.json, sheets, README.md). None when it could not be written -- the check's
    verdict never depends on it."""
    import shutil

    shutil.rmtree(into, ignore_errors=True)  # an earlier check's inspect/ is not this one's
    try:
        from x_forge.frontend import inspect_arms

        inspect_arms.inspect(ports, nats, into, judged.get("stages"))
    except Exception as exc:  # a helper for the diagnosis, not a gate
        print(f"patch check: no inspect/ ({type(exc).__name__}: {exc})", file=sys.stderr)
        return None
    return str(into)


def _quantized(work: Path, python: str, quant: str, prompt: str, n: int, args, score) -> dict:
    """generate.sh again with X_FORGE_QUANTIZATION, scored by the same reference: per
    sequence the gaps, the worst, and the share of tokens that are the reference's best. With
    ``--quantized-gate dequantized`` the reference is the original model holding the
    dequantized export generate.sh names in $OUT/dequantized.json, scored in float32 (the
    export's precision), and ``export`` says how far that export is from the checkpoint."""
    gate = getattr(args, "quantized_gate", None) == "dequantized"
    with tempfile.TemporaryDirectory() as out:
        env = _env(FRAMEWORK_PYTHON=python, OUT=out, BATCH=str(args.batch), OUTPUT_LEN=str(n),
                   PROMPT_FILE=prompt, X_FORGE_QUANTIZATION=quant,
                   **({} if args.input_len is None else {"INPUT_LEN": str(args.input_len)}))  # fmt: skip
        t0 = time.perf_counter()
        gen = subprocess.run(["bash", str(work / "generate.sh")], cwd=work, env=env,
                             capture_output=True, text=True)  # fmt: skip
        rec = {"quantization": quant, "run_s": round(time.perf_counter() - t0, 1), "gated": gate}
        tokens = Path(out) / "tokens.json"
        if gen.returncode != 0 or not tokens.is_file():
            return {**rec, "error": f"generate.sh with X_FORGE_QUANTIZATION={quant} failed "
                    f"(exit {gen.returncode}): {gen.stderr.strip()[-400:]}"}  # fmt: skip
        got = json.loads(tokens.read_text())
        export = ""
        if gate:
            named = Path(out) / "dequantized.json"
            if not named.is_file():
                return {**rec, "tokens": got, "error": "generate.sh wrote no $OUT/dequantized.json "
                        "naming the weights its quantized run decodes to"}  # fmt: skip
            told = json.loads(named.read_text())
            if not isinstance(told, dict) or not told.get("weights"):
                return {**rec, "tokens": got, "error": '$OUT/dequantized.json is not '
                        '{"weights": "<directory>"}'}  # fmt: skip
            export = str((work / told["weights"]).resolve())
            rec["export_dir"] = export
        ref = score("float32" if gate else args.precision, tokens=tokens, export=export)
        if ref.returncode != 0:
            last = (ref.stdout.strip().splitlines() or [""])[-1]
            told = json.loads(last).get("export_problems") if last.startswith("{") else None
            return {
                **rec,
                "tokens": got,
                "error": ("the dequantized export does not fit the model: " + "; ".join(told[:5]))
                if told
                else f"the reference failed: {ref.stderr.strip()[-400:]}",
            }
        rec.update(tokens=got, export=json.loads(ref.stdout.strip().splitlines()[-1]).get("export"),
                   **_gap_facts(ref))  # fmt: skip
        if gate:  # what the person who chose the quantization judges: the same tokens against
            # the checkpoint itself, reported
            orig = score(args.precision, tokens=tokens)
            rec["against_checkpoint"] = (_gap_facts(orig) if orig.returncode == 0 else
                                         {"error": f"the reference failed: {orig.stderr.strip()[-300:]}"})  # fmt: skip
        return rec


def _gap_facts(ref: subprocess.CompletedProcess) -> dict:
    """Per sequence the gaps, the worst, the mean and the share of the reference's best, from a
    reference's output."""
    res = json.loads(ref.stdout.strip().splitlines()[-1])
    gaps = [g[0] for _, g in sorted(res["gaps"].items(), key=lambda kv: int(kv[0]))]
    flat = [x for g in gaps for x in g]
    return {"gaps": gaps, "worst": [round(max(g, default=float("inf")), 4) for g in gaps],
            "mean_gap": round(sum(flat) / len(flat), 4) if flat else None,
            "best_share": round(sum(x == 0 for x in flat) / len(flat), 4) if flat else None}  # fmt: skip


def _quantized_gate(q: dict, args, tol: float) -> list[str]:
    """The problems of a gated quantized run (``--quantized-gate dequantized``); none when the
    quantized run is only reported."""
    if not q.get("gated"):
        return []
    if q.get("error"):
        return [f"{q['quantization']}: {q['error']}"]
    n = args.min_match
    if (
        len(q["gaps"]) != len(q["tokens"])
        or any(len(g) < n for g in q["tokens"])
        or any(w > tol for w in q["worst"])
    ):
        return [f"{q['quantization']}: tokens fall more than {tol} nat below the original model "
                f"holding the dequantized export, within the first {n}: worst per sequence "
                f"{q['worst']}"]  # fmt: skip
    return []


def _build_problems(work: Path, meta: dict, repo: Path) -> list[str]:
    """``--require-build``: the patch's build script, run as the run will run it on every
    kernel trial -- on a fresh tree of the repository at HEAD, into a venv of its own -- must
    build it and pass the repository's tests, write nothing into the tree, and give a package
    that imports from that build and loads no library from the clone."""
    from x_forge.frontend.inmodel import _build, _tree

    script = work / str(meta.get("build") or "")
    if not meta.get("build") or not script.is_file():
        return ['patch.json names no "build" script beside it: the run builds kernel trials of '
                "this repository with it"]  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        src, venv, log = Path(tmp) / "src", Path(tmp) / "venv", Path(tmp) / "build.log"
        _tree(repo, src, None)
        before = {p: p.stat().st_mtime_ns for p in src.rglob("*")}
        why = _build({"patch": work, "meta": meta}, src, venv, log, clone=repo)
        if why:
            return [f"{script.name} on a fresh tree of the repository ($SRC) into a venv of its "
                    f"own ($VENV): {why}: {log.read_text(errors='replace')[-600:]}"]  # fmt: skip
        after = {p: p.stat().st_mtime_ns for p in src.rglob("*")}
        wrote = sorted(str(p.relative_to(src)) for p in after if before.get(p) != after[p])
        if wrote:
            return [f"{script.name} wrote into $SRC ({', '.join(wrote[:5])}): it must build out of "
                    "tree, a build directory under $VENV"]  # fmt: skip
        module = meta.get("kernel_check")
        if not module:
            return ['patch.json names no "kernel_check" module: every kernel trial is checked '
                    "against its PyTorch reference with it"]  # fmt: skip
        got = subprocess.run([str(venv / "bin" / "python"), "-m", str(module), "--help"],
                             capture_output=True, text=True)  # fmt: skip
        if got.returncode != 0:
            return [f"python -m {module} --help fails on the build: {got.stderr.strip()[-400:]}"]
        # The run times every trial's kernel beside the baseline's, both builds in one
        # process under this interpreter, through the module's check and prepare.
        probe = subprocess.run([sys.executable, "-m", "x_forge.frontend.standalone", "probe",
                                "--build", str(venv),
                                "--package", str(meta.get("package", "")), "--module", str(module)],
                               capture_output=True, text=True)  # fmt: skip
        if probe.returncode != 0:
            return [f"{module} cannot be loaded beside another build to time its kernels: "
                    f"{(probe.stdout + probe.stderr).strip()[-400:]}"]  # fmt: skip
    return []


def _unvalidated(args, record: dict, where: str) -> dict:
    """Record a run nobody judged, with the reason, and mark it as unvalidated.

    A patch whose reference could not run is a legitimate outcome: the model's own
    implementation needs more memory than the card has, or weights that are not published.
    What is not legitimate is a record that reads like a checked one. ``reference`` carries
    the reason and ``validated`` is false, so a later reader -- a PR, a prove run, a person
    -- cannot mistake "nothing judged this" for "this passed".
    """
    why = str(getattr(args, "reference_unavailable", "") or "").strip()
    record["reference"] = f"not run ({where}): {why}" if why else f"not run ({where})"
    record["validated"] = False
    record["timing"] = "absent: a reference the check could not run has no pair to time"
    return record


def check(args) -> tuple[list[str], dict]:
    """(problems, record) of the patch in ``args.dir``."""
    work = Path(args.dir).resolve()
    meta = json.loads((work / "patch.json").read_text())
    repo = Path(args.repos) / str(meta.get("repo", ""))
    base, python, package = meta.get("base", ""), meta.get("python", ""), meta.get("package", "")
    record = {"repo": str(repo), "base": base}
    if not (repo / ".git").exists():
        return [f"repo {repo} is not a git clone under {args.repos}"], record
    if _git(repo, "merge-base", "--is-ancestor", base, "HEAD").returncode != 0:
        return [f"base {base!r} is not an ancestor of {repo}'s HEAD"], record
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    diff = _git(repo, "diff", "--binary", f"{base}..{head}").stdout
    if not diff.strip():
        return [f"no change between base {base} and HEAD {head}"], record
    patch = work / f"{repo.name}.patch"
    patch.write_text(diff)  # git's diff, not the agent's
    record.update(head=head, patch=str(patch), url=_git(repo, "remote", "get-url", "origin").stdout.strip(),
                  files=_git(repo, "diff", "--name-only", f"{base}..{head}").stdout.split())  # fmt: skip
    from x_forge.skills.upstream import commit_problems, write_mbox

    problems = commit_problems(repo, base)
    write_mbox(repo, base, patch.with_suffix(".mbox"))
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp) / "fresh"
        subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", str(repo), str(fresh)],
                       check=False)  # fmt: skip
        _git(fresh, "checkout", "-q", base)
        if _git(fresh, "apply", "--check", str(patch)).returncode != 0:
            problems.append(f"{patch.name} does not apply to a fresh clone at {base}")
    prefix = subprocess.run([args.framework_python, "-c", "import sys; print(sys.prefix)"],
                            capture_output=True, text=True).stdout.strip()  # fmt: skip
    where = subprocess.run([python, "-c", f"import {package}; print({package}.__file__)"],
                           capture_output=True, text=True, env=_env())  # fmt: skip
    record["package_file"] = where.stdout.strip()
    if where.returncode != 0 or not where.stdout.strip():
        problems.append(f"{python} cannot import {package!r}: {where.stderr.strip()[-300:]}")
    elif prefix and where.stdout.strip().startswith(prefix):
        problems.append(f"{package} imports from the framework's venv ({prefix}), not the patch")
    if getattr(args, "require_build", False) and not problems:
        problems += _build_problems(work, meta, repo)
    if problems:
        return problems, record
    return score(work, meta, python, args, record), record


def score(work: Path, meta: dict, python: str, args, record: dict,
          into: Path | None = None) -> list[str]:  # fmt: skip
    """generate.sh under ``python``, its tokens scored by the reference: the problems, with
    ``record`` filled. ``check`` runs it on the patch's own interpreter once the patch holds;
    ``patch score`` runs it on another build of the same stack, so a change made after the
    check is judged on the tokens the check judged. ``into``: where an image or video
    comparison writes its record, else beside the patch. ``record["unscored"]``: the reference
    could not score, which says nothing of the tokens."""
    from x_forge.claude.render import render

    problems: list[str] = []
    # The candidate first, then the reference: generate.sh never sees what it is checked against.
    n, tol, prompt = args.min_match, args.tolerance, str(args.prompt_file or PROMPT)
    ability = getattr(args, "missing", "op") == "ability"
    with tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as cond:
        t0 = time.perf_counter()
        extra = {"X_FORGE_CONDITION_OUT": cond} if ability else {}
        run = subprocess.run(["bash", str(work / "generate.sh")], cwd=work,
                             env=_env(FRAMEWORK_PYTHON=python, OUT=out, BATCH=str(args.batch),
                                      OUTPUT_LEN=str(n), PROMPT_FILE=prompt, **extra,
                                      **({} if args.input_len is None
                                         else {"INPUT_LEN": str(args.input_len)})),
                             capture_output=True, text=True)  # fmt: skip
        record["patched_s"] = round(time.perf_counter() - t0, 1)
        got_path = Path(out) / "tokens.json"
        if run.returncode != 0:
            return [f"generate.sh failed (exit {run.returncode}): {run.stderr.strip()[-400:]}"]
        if not got_path.is_file():
            # No tokens: an image or a video. The reference is then the framework's own
            # plain-torch path for the same op, not transformers -- there is nothing to
            # teacher-force, but there is something to compare, and the op gain to measure.
            if getattr(args, "no_reference", False):
                _unvalidated(args, record, "--no-reference")
                return problems
            if ability:
                return _ability(args, work, python, Path(out), Path(cond), record)
            return _by_native(work, python, Path(out), record, getattr(args, "margin", None), into,
                              getattr(args, "missing", "op"))  # fmt: skip
        if args.input_len is None:  # tokens are scored on the prompt they continue
            return ["generate.sh wrote tokens.json: pass --input-len to score them"]
        got = json.loads(got_path.read_text())
        if getattr(args, "no_reference", False):
            # Everything above still had to hold: the patch is git's own diff, it applies
            # to a fresh clone at its base commit, the patched package imports from the
            # patch and not the framework's venv, and generate.sh ran the model to
            # completion under it. What is skipped is only the comparison against a
            # transformers reference -- there is no token to score in an image or a video.
            # So this says the patch builds and the model runs with it, and says NOTHING
            # about whether the output is right. Judge that yourself.
            record["output"] = got
            _unvalidated(args, record, "--no-reference")
            return problems

        # The model's own reference runner, when transformers cannot load it (patch.json).
        runner = str((work / meta["reference"]).resolve()) if meta.get("reference") else ""

        def teacher(dtype: str, rows: list[int] | None = None, draws: int = 1, tokens=None,
                    export: str = ""):  # fmt: skip
            """Teacher forcing on the candidate's own tokens, on the run's device; ``export``:
            a directory of dequantized weights the reference model holds in place of its own."""
            return subprocess.run([
                meta.get("reference_python") or args.reference_python or args.framework_python,
                "-c", render("patch-reference.py.j2"), args.model, str(args.batch), str(args.input_len), str(n),
                "1" if args.trust_remote_code or meta.get("trust_remote_code") else "0",
                str(tokens or got_path), prompt, dtype,
                ",".join(map(str, rows)) if rows else "", str(draws), runner, export],
                capture_output=True, text=True, env=_env())  # fmt: skip

        ref = teacher(args.precision)
        if ref.returncode != 0:
            record["unscored"] = True
            return [
                f"the reference failed ({ref.stderr.strip()[-400:]}); patch.json's "
                '"reference_python" (GPU torch and what loads the model), "trust_remote_code", '
                'or "reference" (a runner with load(model, dtype, device)) set it up'
            ]
        res = json.loads(ref.stdout.strip().splitlines()[-1])
        first = [res["gaps"][k][0] for k in sorted(res["gaps"], key=int)]
        gaps, judge = list(first), [args.precision] * len(first)
        # A sequence the first pass fails: float32 judges all its positions, over DRAWS forwards.
        again = [i for i, g in enumerate(first)
                 if i < len(got) and len(got[i]) >= n and max(g, default=0) > tol]  # fmt: skip
        fp32 = None
        if again:
            ref32 = teacher("float32", again, DRAWS)
            fp32 = {
                "rows": again,
                "error": ref32.stderr.strip()[-400:] if ref32.returncode else None,
            }
            if not ref32.returncode:
                res32 = json.loads(ref32.stdout.strip().splitlines()[-1])
                fp32.update(device=res32["device"], gaps=res32["gaps"], excused={})
                for k, runs in res32["gaps"].items():
                    # per token: its smallest gap over the draws, and their spread
                    ls = [(min(c), max(c) - min(c)) for c in zip(*runs, strict=True)]
                    gaps[int(k)] = [max(0.0, lo - s) for lo, s in ls]
                    judge[int(k)] = "float32"
                    fp32["excused"][k] = sum(lo > tol >= lo - s for lo, s in ls)
                    if fp32["excused"][k] * 8 > len(ls):
                        problems.append(
                            f"sequence {k}: the reference is too unstable to judge -- "
                            f"{fp32['excused'][k]} of {len(ls)} tokens pass only within its own "
                            f"spread over {DRAWS} perturbed float32 forwards")  # fmt: skip
        quant = getattr(args, "quantization", None)
        if quant and quant != "auto" and not problems:
            record["quantized"] = _quantized(work, python, quant, prompt, n, args, teacher)
            problems += _quantized_gate(record["quantized"], args, tol)
        if getattr(args, "steps", False) and not problems:  # reported beside the tokens
            record["steps"] = _steps(work, python, meta, args, prompt)
    worst = [round(max(r, default=float("inf")), 4) for r in gaps]
    record.update(tokens=got, gaps=gaps, worst=worst, judge=judge, judge_first=args.precision, first_gaps=first, fp32=fp32,
                  tolerance=tol, required=n, transformers=res.get("transformers"),
                  prompt_file=prompt)  # fmt: skip
    if len(gaps) != len(got) or any(len(g) < n for g in got) or any(w > tol for w in worst):
        problems.append(f"tokens fall more than {tol} nat below transformers' best within the "
                        f"first {n}: worst per sequence {worst} ({len(got)} of {args.batch})")  # fmt: skip
    return problems


def _precision_fact(p: dict | None) -> str | None:
    """One line for PR.md: each arm's precision, and a mismatch said in words."""
    if not p or (p.get("port") is None and p.get("reference") is None):
        return None

    def one(x):
        return ", ".join(f"{k} {v}" for k, v in x.items()) if x else "not recorded"

    line = f"{one(p.get('port'))} / {one(p.get('reference'))}"
    return line + (" -- DIFFERENT: the reference adds its own precision's error"
                   if p.get("match") is False else "")  # fmt: skip


def _steps_facts(s: dict | None) -> dict:
    if not s:
        return {}
    if s.get("error"):
        return {"steps against the reference": f"not compared ({s['error'][:200]})"}
    w = s.get("worst") or {}
    label = f"{w.get('block')}.{w.get('layer')}.{w.get('step')}"
    rows = s.get("steps") or []
    scored = sum("rel_err" in r for r in rows)
    return {
        "steps compared with the reference's modules": scored,
        "steps not compared (no module, other size)": len(rows) - scored,
        "worst step (relative error)": f"{label} {w.get('rel_err', 0):.3g}" if w else None,
    }


def _quantized_facts(q: dict | None) -> dict:
    if not q:
        return {}
    name = q["quantization"]
    if q.get("error"):
        return {f"{name}: scored": f"no ({q['error'][:200]})"}
    facts = {f"{name}: worst gap per sequence (nat)": q["worst"],
             f"{name}: mean gap (nat)": q["mean_gap"],
             f"{name}: share of tokens the reference's best": q["best_share"]}  # fmt: skip
    if q.get("export"):  # gated against its own dequantized weights; the format's loss, reported
        e = q["export"]
        facts[f"{name}: judged against"] = "the original model holding its dequantized weights"
        facts[f"{name}: mean relative error of those weights"] = round(e["mean_rel_error"], 6)
        facts[f"{name}: worst tensors"] = ", ".join(f"{k} {v}" for k, v in e["worst"])
        c = q.get("against_checkpoint") or {}
        facts[f"{name}: against the checkpoint, worst gap per sequence (nat)"] = (
            c.get("worst") if not c.get("error") else f"not scored ({c['error'][:200]})"
        )
        facts[f"{name}: against the checkpoint, share of tokens its best"] = c.get("best_share")
    return facts


UNSCORED = 2  # patch score: nothing was judged (the reference, or generate.sh's contract)


def rescore(args) -> int:
    """``patch score``: the scoring of ``check`` alone, generate.sh under ``--python`` (another
    build of the patched stack), the record written to ``--out``. The patch's own files,
    check.json, PR.md and quality.json, are left as its check wrote them. Exit 1: the output
    fails; UNSCORED: it could not be judged."""
    work, out = Path(args.dir).resolve(), Path(args.out).resolve()
    meta = json.loads((work / "patch.json").read_text())
    record = {"python": args.python, "dir": str(work)}
    package = meta.get("package", "")
    where = subprocess.run([args.python, "-c", f"import {package}; print({package}.__file__)"],
                           capture_output=True, text=True, env=_env())  # fmt: skip
    record["package_file"] = where.stdout.strip()  # which build generate.sh is given
    if "FRAMEWORK_PYTHON" not in (work / "generate.sh").read_text():
        # A script that names its interpreter itself runs the build it names, never this one.
        problems, record["unscored"] = ["generate.sh does not run under $FRAMEWORK_PYTHON"], True
    elif where.returncode != 0 or not record["package_file"]:
        problems = [f"{args.python} cannot import {package!r}: {where.stderr.strip()[-300:]}"]
    else:
        out.with_suffix("").mkdir(parents=True, exist_ok=True)
        problems = score(work, meta, args.python, args, record, out.with_suffix(""))
    record["pass"] = not problems
    out.write_text(json.dumps(record, indent=1) + "\n")
    for p in problems:
        print(f"patch score: FAIL {p}")
    if problems and record.get("unscored"):
        return UNSCORED
    if not problems:
        how = (f"tokens within {record['tolerance']} nat of the reference (worst "
               f"{max(record['worst'], default=0)})" if "tolerance" in record
               else record.get("reference") or "output compared")  # fmt: skip
        print(f"patch score: PASS {args.python}: {how} -> {args.out}")
    return 0 if not problems else 1


def run(args) -> int:
    if args.patch_command == "score":
        return rescore(args)
    from x_forge.skills.upstream import measured_pr

    problems, record = check(args)
    work = Path(args.dir).resolve()
    quality = record.get("quality") or {}
    facts = {
        "repository": record.get("url"), "base": record.get("base"), "head": record.get("head"),
        "files": ", ".join(record.get("files") or []), "reference": record.get("reference"),
        "tolerance (nat)": record.get("tolerance"), "tokens checked per sequence": record.get("required"),
        "worst gap per sequence (nat)": record.get("worst"), "judged in": record.get("judge"),
        "transformers": record.get("transformers"), "quality": quality.get("verdict"),
        "strong check (reference arm)": (record.get("official") or {}).get("arm"),
        "strong check verdict": (record.get("official") or {}).get("verdict"),
        "precision, port / reference": _precision_fact((record.get("official") or {}).get("precision")),
        "weak check (input withheld)": (record.get("conditioning") or {}).get("verdict"),
        "baseline (framework before the port)": (
            f"{record['baseline'].get('mode')}: {record['baseline'].get('verdict')}"
            if (record.get("baseline") or {}).get("ran")
            else (record.get("baseline") or {}).get("why")),
        "weak check run": (record.get("conditioning") or {}).get("withheld"),
        "outputs asked / missing": (
            f"{', '.join(record['outputs']['asked']) or '-'} / "
            f"{', '.join(record['outputs']['missing']) or 'none'}"
            if record.get("outputs") else None),
        "check run, patched (s)": record.get("patched_s"),
        "check run, reference (s)": record.get("native_s"),
        "check ratio (load-dominated, not a speed figure)": record.get("check_ratio"),
        **_quantized_facts(record.get("quantized")),
        **_steps_facts(record.get("steps")),
        "check": "FAIL" if problems else "PASS",
    }  # fmt: skip
    if record.get("head") and not measured_pr(work / "PR.md", facts):
        problems.append("no PR.md: write the pull-request description beside patch.json")
    record["pass"] = not problems
    # A numpy scalar anywhere in the record (a compare's value, or a bool made from two) must
    # not lose the record: this file is the verdict, written after the whole port is paid for.
    (work / "check.json").write_text(
        json.dumps(record, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        + "\n"
    )
    for p in problems:
        print(f"patch check: FAIL {p}")
    if not problems:
        # The message must only describe checks that actually ran: a record may have no
        # tolerance (the --no-reference path).
        if "tolerance" in record:
            how = (f"tokens within {record['tolerance']} nat of transformers "
                   f"(worst {max(record['worst'])})")  # fmt: skip
        elif record.get("quality"):
            how = f"output matches {record['reference']}"
        else:
            how = (
                "the model runs under the patch; its output was NOT checked "
                f"({record.get('reference', 'reference skipped')})"
            )
        print(f"patch check: PASS {record['repo']} {record['base'][:12]}..{record['head'][:12]} "
              f"({len(record['files'])} files); {how} -> {record['patch']}")  # fmt: skip
        q = record.get("quantized")
        if q:
            how = "gated on its dequantized weights" if q.get("gated") else "reported, not gated"
            print(f"patch check: {q['quantization']} ({how}): "
                  + (q["error"] if q.get("error") else
                     f"worst gap per sequence {q['worst']} nat, mean {q['mean_gap']}, "
                     f"{q['best_share']:.0%} of tokens the reference's best"))  # fmt: skip
        for k in (record.get("fp32") or {}).get("gaps") or {}:
            print(
                f"patch check: sequence {k} judged in float32 on {record['fp32']['device']} "
                f"({record['judge_first']} {max(record['first_gaps'][int(k)]):.4f} -> {record['worst'][int(k)]}; "
                f"{record['fp32']['excused'][k]} tokens within the reference's own spread)"
            )
    return 0 if not problems else 1
