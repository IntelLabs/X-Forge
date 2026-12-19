"""``patch check``: the gate on a patch an agent wrote to make a framework run a model (an
architecture or op it lacks). The agent writes, builds and debugs the patch; this decides.

<dir>/patch.json: {"python": <the patched stack's interpreter>, "repo": <clone under --repos,
patch committed on top of "base">, "base": <commit>, "package": <the module it patches>}.
<dir>/generate.sh: runs the model under $FRAMEWORK_PYTHON, greedy, on
``xe_forge.frontend.profile.token_ids(vocab, $BATCH, $INPUT_LEN, $PROMPT_FILE)``, generating
$OUTPUT_LEN tokens, and writes $OUT/tokens.json ([[generated ids], ...]). The check sets those:
the prompt is natural text (the run's --prompt-file, else PROMPT below), never the run's
synthetic ids -- on those every next-token distribution is flat, so near-ties decide tokens and
a correct quantized patch fails at random; OUTPUT_LEN is the tokens it scores.

Checks, in order: the patch is git's own diff of base..HEAD and applies to a fresh clone at
base; the patched package imports from outside the framework's venv; then each of generate.sh's
first --min-match tokens of every sequence is within --tolerance nat of the best token of a
Hugging Face transformers reference fed the same prefix (teacher forcing: one forward per
sequence, on the GPU in --precision, bf16 unless the run declares another) -- under patch.json's "reference_python" (the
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
Exit 0 passes.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

PROMPT = Path(__file__).with_name("patch_prompt.txt")  # plain English prose, any tokenizer
DRAWS = 8  # float32 forwards of a sequence the first pass fails: one clean, the rest perturbed

_REFERENCE = """
import json, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers
from xe_forge.frontend import profile
model_id, batch, input_len, n, trust = sys.argv[1], *map(int, sys.argv[2:5]), sys.argv[5] == "1"
got = json.load(open(sys.argv[6]))
prompt_file, dtype, draws = sys.argv[7] or None, sys.argv[8], int(sys.argv[10])
rows = [int(i) for i in sys.argv[9].split(",")] if sys.argv[9] else range(min(len(got), batch))
dev = profile.device_type()
if dev == "cpu":
    sys.exit("the reference interpreter sees no GPU")
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust)
m = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype), trust_remote_code=trust)
try:
    m = m.to(dev).eval()
except RuntimeError as e:  # float32 that does not fit the GPU runs on the CPU
    if dtype != "float32" or "out of memory" not in str(e).lower():
        raise
    m, dev = m.to("cpu").eval(), "cpu"
prompts = profile.token_ids(profile.hf_vocab(tok), batch, input_len, prompt_file)
seed = [None]  # draw k > 0: the embeddings times (1 + 1e-6 * N(0, 1)), seeded k
def perturb(mod, inp, out):
    if seed[0] is None:
        return out
    z = torch.randn(out.shape, generator=torch.Generator().manual_seed(seed[0]))
    return out * (1 + 1e-6 * z.to(out.device, out.dtype))
m.get_input_embeddings().register_forward_hook(perturb)
gaps = {}
for i in rows:
    p, g = prompts[i], got[i][:n]  # one row, the whole sequence's logits: no batch, no slice
    gaps[i] = []
    for k in range(draws):
        seed[0] = k or None
        with torch.no_grad():
            x = torch.tensor([p + g], device=dev)
            lp = m(input_ids=x, use_cache=False).logits[0, len(p) - 1:-1].float().log_softmax(-1)
        best = lp.max(-1).values
        gaps[i].append((best - lp[torch.arange(len(g), device=dev),
                                  torch.tensor(g, device=dev)]).tolist())
print(json.dumps({"gaps": gaps, "device": dev,
                  "transformers": [transformers.__version__, transformers.__file__]}))
"""


def _native(work: Path, python: str, out: Path) -> tuple[subprocess.CompletedProcess, float]:
    """generate.sh again, with the framework's own plain-torch path instead of the new op.

    ``XE_FORGE_NATIVE=1`` asks generate.sh for vLLM's ``custom_ops: ["none"]`` and the torch
    attention backend: the same build, weights, seed and precision, with the patched kernels
    unused. So the comparison differs in one thing only -- who runs the op -- which is what a
    reference has to do. The two wall times are the patch's worth: the op gain.
    """
    t0 = time.perf_counter()
    run = subprocess.run(["bash", str(work / "generate.sh")], cwd=work, capture_output=True,
                         text=True, env=_env(FRAMEWORK_PYTHON=python, OUT=str(out),
                                             XE_FORGE_NATIVE="1"))  # fmt: skip
    return run, time.perf_counter() - t0


def _withheld(work: Path, python: str, out: Path) -> tuple[subprocess.CompletedProcess, float]:
    """generate.sh again, with the ability's new input withheld.

    An ability the framework never served has no path that could run it before the patch, so
    ``XE_FORGE_NATIVE=1`` has nothing to name and there is no reference run to compare
    against. What can still be established is that the new input reaches the model:
    ``XE_FORGE_CONDITION=0`` asks generate.sh for the same run without it, and the artifacts
    must then differ. They differ for any patch that reads the input at all -- so this
    catches an input that is accepted and dropped, which is the failure that otherwise passes
    every structural check, and it does NOT establish that the input is read *correctly*.
    """
    t0 = time.perf_counter()
    run = subprocess.run(["bash", str(work / "generate.sh")], cwd=work, capture_output=True,
                         text=True, env=_env(FRAMEWORK_PYTHON=python, OUT=str(out),
                                             XE_FORGE_CONDITION="0"))  # fmt: skip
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
    if rounded:
        record["settings"]["rounded"] = rounded
    return problems


def _sound_problems(out: Path, record: dict) -> list[str]:
    """What is wrong with the port's sound on its own, before any compare.

    Every compare is one run against another, so a port whose sound is silent passes beside
    a reference or a withheld run that is silent too -- and in the weak check a silent port
    beside a sounding withheld run even reads as "the input is read". So the sound is judged
    once by itself: a real rate, one or two channels, some length, not silent.
    """
    from xe_forge.frontend import quality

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
    had loaded (XE_FORGE_CONDITION_OUT). Loading the model is most of a short check run --
    the second load was 127 s and 220 s of the two A2V checks -- so a generate.sh that does
    both in one process saves it. One that does not gets the separate run, as before.
    """
    from xe_forge.frontend import quality

    with tempfile.TemporaryDirectory() as tmp:
        off = Path(tmp)
        if same_process is not None and any(same_process.iterdir()):
            off = same_process
            record["withheld"] = "same process as the patched run (the model loaded once)"
        else:
            withheld, withheld_s = _withheld(work, python, off)
            record["withheld_s"] = round(withheld_s, 1)
            record["withheld"] = (
                "a separate run (generate.sh does not honour XE_FORGE_CONDITION_OUT)"
            )
            if withheld.returncode != 0:
                return [
                    "the run with the ability's input withheld (XE_FORGE_CONDITION=0) failed, "
                    f"so nothing establishes that the input is read: "
                    f"{withheld.stderr.strip()[-400:]}. generate.sh must honour "
                    "XE_FORGE_CONDITION=0 by running the same workload without the new input"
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
                "withholding the ability's input (XE_FORGE_CONDITION=0) changed nothing in the "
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
    already serves (XE_FORGE_BASELINE=1), and the reference runs that same mode
    (XE_FORGE_BASELINE=1 XE_FORGE_NATIVE=1). The rule, stage by stage: the port may sit no
    further from its reference than the framework sits from its own, plus the compare's usual
    margin -- or the stage's own pass limit, where that allows more. Returns the stages where
    it is worse; an empty list excuses what the strong check
    flagged, because the framework already had it.
    """
    from xe_forge.frontend import quality

    mode = getattr(args, "baseline_mode", None)
    if not mode:
        record["baseline"] = {"ran": False, "why": "no served mode this ability extends was named"}
        return []
    pre = getattr(args, "framework_python", None) or python
    repeat = max(1, int(getattr(args, "check_repeat", 1) or 1))
    with tempfile.TemporaryDirectory() as root:
        runs, dirs = {}, {"framework": [], "reference": []}
        for name, py, extra in (("framework", pre, {}),
                                ("reference", python, {"XE_FORGE_NATIVE": "1"})):  # fmt: skip
            for i in range(repeat):
                out = Path(root) / f"{name}{i}"
                out.mkdir()
                t0 = time.perf_counter()
                done = subprocess.run(["bash", str(work / "generate.sh")], cwd=work,
                                      capture_output=True, text=True,
                                      env=_env(FRAMEWORK_PYTHON=py, OUT=str(out),
                                               XE_FORGE_BASELINE="1", **extra))  # fmt: skip
                runs.setdefault(name, round(time.perf_counter() - t0, 1))
                if done.returncode != 0:
                    record["baseline"] = {
                        "ran": False, "mode": mode,
                        "why": f"the {name} run of {mode} failed: {done.stderr.strip()[-300:]}",
                    }  # fmt: skip
                    return []
                dirs[name].append(out)
        pair = {"A": dirs["reference"], "B": dirs["framework"]}
        base = quality.quality(work, pair, pair)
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
    record["baseline"] = {"ran": True, "mode": mode, "framework_python": pre,
                          "stages": compared, "run_s": runs, "repeat": repeat,
                          "verdict": "worse" if worse else "no worse than the framework"}  # fmt: skip
    return worse


def _timed(work: Path, py: str, steps: int, repeat: int, **arm_env) -> dict:
    """One arm's speed run (generate.sh with XE_FORGE_TIMED=1): its timing.json, or why not."""
    import statistics

    with tempfile.TemporaryDirectory() as out:
        t0 = time.perf_counter()
        done = subprocess.run(["bash", str(work / "generate.sh")], cwd=work,
                              capture_output=True, text=True,
                              env=_env(FRAMEWORK_PYTHON=py, OUT=out, XE_FORGE_TIMED="1",
                                       XE_FORGE_TIMED_STEPS=str(steps),
                                       XE_FORGE_TIMED_REPEAT=str(repeat), **arm_env))  # fmt: skip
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
        arms["reference"] = _timed(work, python, steps, repeat, XE_FORGE_NATIVE="1")
    if getattr(args, "baseline_mode", None):
        pre = getattr(args, "framework_python", None) or python
        arms["served_mode"] = _timed(work, pre, steps, repeat, XE_FORGE_BASELINE="1")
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
    problems += _settings_problems(args, out, record)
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
        if not problems:
            _timing(args, work, python, record)  # the port alone, and the served mode if any
        return problems
    strong = {"patched_s": record.get("patched_s")}
    found = _by_native(work, python, out, strong, "ability",
                       max(1, int(getattr(args, "check_repeat", 1) or 1)))  # fmt: skip
    # The baseline decides what the strong check alone cannot: whether a gap it flags was
    # already in the framework. Worse than the framework is a failure even where the strong
    # check passed; no worse excuses what it flagged.
    worse = _baseline(args, work, python, strong.get("quality") or {}, record)
    excused = bool(found) and record.get("baseline", {}).get("ran") and not worse
    if excused:
        record["baseline"]["excused"] = found
        found = []
    found = found + worse
    record["official"] = {
        "arm": arm, "verdict": (strong.get("quality") or {}).get("verdict"),
        "native_s": strong.get("native_s"), "quality": strong.get("quality"),
        "problems": found,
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
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "OPENAI_"))}
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH")) if p)
    return {**env, **extra}


def _by_native(work: Path, python: str, patched: Path, record: dict,
               missing: str = "op", repeat: int = 1) -> list[str]:  # fmt: skip
    """Judge an image or video patch against what could already run the model.

    Writes ``quality.json`` beside the patch: the artifacts generate.sh saved (the prompt
    embedding, the step-1 and final latents, the picture or the frames), stage by stage. The
    gate is the earliest stage present, since the sampling loop amplifies a difference the
    further down you look. ``check_ratio`` is the two wall times of that pair -- load-dominated, not a speed figure.
    """
    from xe_forge.frontend import quality

    with tempfile.TemporaryDirectory() as nat, tempfile.TemporaryDirectory() as more:
        native, native_s = _native(work, python, Path(nat))
        record["native_s"] = round(native_s, 1)
        if native.returncode != 0:
            return [
                "the native run (XE_FORGE_NATIVE=1: what could already run this model) "
                f"failed, so the patch has no reference: {native.stderr.strip()[-400:]}. "
                "generate.sh must honour XE_FORGE_NATIVE"
            ]
        # Repeats: the reference again, which gives its run-to-run spread (the noise floor the
        # compare and the baseline rule allow), and the port again, whose worst run is judged.
        nats, ports = [Path(nat)], [patched]
        for i in range(1, max(1, repeat)):
            for arm, env, into in (("reference", {"XE_FORGE_NATIVE": "1"}, nats),
                                   ("port", {}, ports)):  # fmt: skip
                d = Path(more) / f"{arm}{i}"
                d.mkdir()
                again = subprocess.run(["bash", str(work / "generate.sh")], cwd=work,
                                       capture_output=True, text=True,
                                       env=_env(FRAMEWORK_PYTHON=python, OUT=str(d), **env))  # fmt: skip
                if again.returncode != 0:
                    return [f"repeat {i + 1} of the {arm} run failed: "
                            f"{again.stderr.strip()[-400:]}"]  # fmt: skip
                into.append(d)
        record["repeat"] = len(nats)
        # NOT an op gain, and no longer reported as one. Both wall times come from the
        # correctness run, which is XE_FORGE_CHECK_STEPS steps (default 1) and includes
        # loading the model, so for a model that loads for 30 s and computes for 5 s the
        # ratio measures the load. Three runs reported such ratios as the patch's worth and
        # all three were meaningless: sglang-pixart-sigma 0.945, sglang-ltx23-distilled
        # 0.96, sglang-cogvideox-2b 1.038. A speed figure has to be a warm one at the
        # measured workload, which is what --prove does later, per workload.
        if record.get("patched_s"):
            record["check_ratio"] = round(native_s / record["patched_s"], 3)
        judged = quality.quality(work, {"A": nats, "B": ports}, {"A": nats, "B": ports})
        # What XE_FORGE_NATIVE=1 actually ran depends on what was missing, so the record has
        # to say which: a patch that adds a whole architecture is referenced against the
        # framework's generic diffusers backend, not against a plain-torch path for an op
        # it does not have. Calling both "the plain-torch path" mislabelled the arm.
        arm = {"model": "the framework's diffusers backend",
               "ability": "the arm XE_FORGE_NATIVE=1 runs (the model's own code or the fallback)"
               }.get(missing, "the framework's plain-torch path")  # fmt: skip
        record["reference"] = f"{arm} ({judged['verdict']})"
        record["quality"] = judged
        if judged["verdict"] == "absent":
            return [
                "generate.sh saved nothing the check can compare. Write the prompt embedding, "
                "the step-1 and final latents and the picture (or the frames) into $OUT, with "
                "the names the patch prompt lists"
            ]
        if judged["verdict"] in ("fail", "inconclusive"):
            return [
                "the patched output does not match the framework's own torch path: "
                + "; ".join(
                    f"{s['stage']} {s['verdict']} ({s['why']})"
                    for s in judged["stages"]
                    if s["verdict"] in ("fail", "inconclusive")
                )
            ]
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
    from xe_forge.skills.upstream import commit_problems, write_mbox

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
    if problems:
        return problems, record
    # The candidate first, then the reference: generate.sh never sees what it is checked against.
    n, tol, prompt = args.min_match, args.tolerance, str(args.prompt_file or PROMPT)
    ability = getattr(args, "missing", "op") == "ability"
    with tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as cond:
        t0 = time.perf_counter()
        extra = {"XE_FORGE_CONDITION_OUT": cond} if ability else {}
        run = subprocess.run(["bash", str(work / "generate.sh")], cwd=work,
                             env=_env(FRAMEWORK_PYTHON=python, OUT=out, BATCH=str(args.batch),
                                      INPUT_LEN=str(args.input_len), OUTPUT_LEN=str(n),
                                      PROMPT_FILE=prompt, **extra),
                             capture_output=True, text=True)  # fmt: skip
        record["patched_s"] = round(time.perf_counter() - t0, 1)
        got_path = Path(out) / "tokens.json"
        if run.returncode != 0:
            return [
                f"generate.sh failed (exit {run.returncode}): {run.stderr.strip()[-400:]}"
            ], record
        if not got_path.is_file():
            # No tokens: an image or a video. The reference is then the framework's own
            # plain-torch path for the same op, not transformers -- there is nothing to
            # teacher-force, but there is something to compare, and the op gain to measure.
            if getattr(args, "no_reference", False):
                return problems, _unvalidated(args, record, "--no-reference")
            if ability:
                return _ability(args, work, python, Path(out), Path(cond), record), record
            return _by_native(work, python, Path(out), record,
                              getattr(args, "missing", "op")), record  # fmt: skip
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
            return problems, _unvalidated(args, record, "--no-reference")

        def score(dtype: str, rows: list[int] | None = None, draws: int = 1):
            """Teacher forcing on the candidate's own tokens, on the GPU."""
            return subprocess.run([
                meta.get("reference_python") or args.reference_python or args.framework_python,
                "-c", _REFERENCE, args.model, str(args.batch), str(args.input_len), str(n),
                "1" if args.trust_remote_code or meta.get("trust_remote_code") else "0",
                str(got_path), prompt, dtype,
                ",".join(map(str, rows)) if rows else "", str(draws)],
                capture_output=True, text=True, env=_env())  # fmt: skip

        ref = score(args.precision)
        if ref.returncode != 0:
            return [
                f"the transformers reference failed ({ref.stderr.strip()[-400:]}); patch.json's "
                '"reference_python" (GPU torch and a transformers that loads the model) and '
                '"trust_remote_code" set it up'
            ], record
        res = json.loads(ref.stdout.strip().splitlines()[-1])
        first = [res["gaps"][k][0] for k in sorted(res["gaps"], key=int)]
        gaps, judge = list(first), [args.precision] * len(first)
        # A sequence the first pass fails: float32 judges all its positions, over DRAWS forwards.
        again = [i for i, g in enumerate(first)
                 if i < len(got) and len(got[i]) >= n and max(g, default=0) > tol]  # fmt: skip
        fp32 = None
        if again:
            ref32 = score("float32", again, DRAWS)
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
    worst = [round(max(r, default=float("inf")), 4) for r in gaps]
    record.update(tokens=got, gaps=gaps, worst=worst, judge=judge, judge_first=args.precision, first_gaps=first, fp32=fp32,
                  tolerance=tol, required=n, transformers=res.get("transformers"),
                  prompt_file=prompt)  # fmt: skip
    if len(gaps) != len(got) or any(len(g) < n for g in got) or any(w > tol for w in worst):
        problems.append(f"tokens fall more than {tol} nat below transformers' best within the "
                        f"first {n}: worst per sequence {worst} ({len(got)} of {args.batch})")  # fmt: skip
    return problems, record


def run(args) -> int:
    from xe_forge.skills.upstream import measured_pr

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
        # The message must only describe checks that actually ran. Reading
        # record['tolerance'] unconditionally raised KeyError on the --no-reference path --
        # after the patch had PASSED -- and the caller read the crash as a failed gate.
        # Three models' worth of working XPU ops (Z-Image, Qwen-Image, Wan2.2) were
        # discarded by this line reporting a success.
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
        for k in (record.get("fp32") or {}).get("gaps") or {}:
            print(
                f"patch check: sequence {k} judged in float32 on {record['fp32']['device']} "
                f"({record['judge_first']} {max(record['first_gaps'][int(k)]):.4f} -> {record['worst'][int(k)]}; "
                f"{record['fp32']['excused'][k]} tokens within the reference's own spread)"
            )
    return 0 if not problems else 1
