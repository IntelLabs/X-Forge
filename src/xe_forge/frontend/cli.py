"""The framework frontend's commands: run, optimize (an existing kernels.yaml again), calibrate.

Anything after ``--`` is passed unchanged to every Xe-Forge run ``optimize`` starts.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import xe_forge
from xe_forge.frontend import CACHE
from xe_forge.frontend.abilities import KINDS

COMMANDS = ("optimize", "run", "calibrate", "abilities", "port-time")
SRC_DIR = Path(xe_forge.__file__).resolve().parents[1]
REPO_DIR = SRC_DIR.parent


# ── capture ────────────────────────────────────────────────────────────────


def _tool(python: str, *argv: str, problems: list | None = None, **env: str) -> int:
    """An ``xe-forge-skill`` tool under ``python``, with this package on its path; the PROBLEM
    lines it prints are added to ``problems`` when given."""
    full = dict(os.environ, **env)
    full["PYTHONPATH"] = os.pathsep.join(p for p in (str(SRC_DIR), full.get("PYTHONPATH")) if p)
    cmd = [python, "-m", "xe_forge.skills", *argv]
    print(f"run: {shlex.join(cmd)}", flush=True)
    if problems is None:
        return subprocess.call(cmd, env=full)
    proc = subprocess.run(cmd, env=full, stdout=subprocess.PIPE, text=True)
    print(proc.stdout, end="", flush=True)
    problems += [
        ln.split(": PROBLEM ", 1)[1] for ln in proc.stdout.splitlines() if ": PROBLEM " in ln
    ]
    return proc.returncode


def _shapes(ops, top: int | None = 12) -> list[dict]:
    """The op's distinct shapes, most device time first: identical ones merged, so a shape
    that runs rarely (prefill next to many decode steps) is never crowded out."""
    from xe_forge.frontend.canonical import _named_dims as named_dims

    merged: dict[str, dict] = {}
    for o in ops:
        if not o.calls:
            continue
        dims, dtypes = named_dims(o), [a.dtype if a else None for a in o.args]
        m = merged.setdefault(json.dumps([dims, dtypes], sort_keys=True), {"dims": dims,
                              "calls": 0, "us": 0.0, "kernels": {}, "dtype": next((d for d in dtypes
                              if d and d.startswith(("bfloat", "float"))), None)})  # fmt: skip
        m["calls"] += o.calls
        m["us"] += o.device_us
        for k, t in o.kernel_symbols.items():
            m["kernels"][k] = m["kernels"].get(k, 0.0) + t
    return [
        {"dims": m["dims"], "calls": m["calls"], "us_per_call": round(m["us"] / m["calls"], 3),
         "kernels_per_call": {k: round(t / m["calls"], 3) for k, t in m["kernels"].items()},
         "dtype": m["dtype"]}
        for m in sorted(merged.values(), key=lambda m: -m["us"])[:top]
    ]  # fmt: skip


def _json_or_empty(path: Path) -> dict:
    """A JSON object from ``path``; {} when the file is missing, unreadable or not an object."""
    try:
        got = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def _agent(step: str, template: str, context: dict, cwd: Path, answer: str, python, turns):
    """One agent step; None when it gave no answer (the reason is printed)."""
    from xe_forge.frontend import agent

    try:
        return agent.run(template, context, cwd, answer, python or sys.executable, turns)
    except (RuntimeError, OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        print(f"{step}: {exc}", file=sys.stderr)
        return None


# ── the workload ───────────────────────────────────────────────────────────
# What one measured run is. A text decoder is a batch of sequences, a prefill and some
# decode steps; a vision model is some frames at a resolution over some denoising steps --
# one frame being a still image, so Flux and LTX are the same kind.
# Neither set of numbers means anything to the other, so each kind names its own and the
# capture template is told which it is.
#
# Adding a kind: add its fields here and say what they mean in frontend-capture.md.j2.
# Nothing downstream of the capture needs to change -- analyze, inputs, optimize and
# port-back work on ops, shapes and kernels, and the axis a shape varies along is whatever
# the naming agent declares (``token_arg``), not something this file decides.
WORKLOADS = {
    "text": ("batch", "input_len", "output_len"),
    "vision": (
        "batch",
        "steps",
        "height",
        "width",
        "frames",
        "input_images",
        "input_audios",
        "input_videos",
        "input_masks",
        "prompt",
        "negative_prompt",
    ),
}
# The workload field of each input kind, and the flag's list it is built from.
INPUT_FIELDS = {"input_images": "input_image", "input_audios": "input_audio",
                "input_videos": "input_video", "input_masks": "input_mask"}  # fmt: skip
# Steps when neither the run nor the mode says: only for a mode the sweep found no default
# for. Not a default of --steps, so the run can tell "not given" from "28 given" -- a fixed
# number there made a 1-step decoder run 30 steps (a trace too big to load) and nobody said.
DEFAULT_STEPS = 28


def resolve_steps(a, row: dict | None) -> str | None:
    """Sets ``a.steps`` and ``a.steps_of`` from the run and the mode; returns what to report.

    ``row`` is the abilities row (or the part of it ``port/steps.json`` keeps): its
    ``default_steps`` is what the mode runs when nobody chooses, read from its code or config,
    and ``steps_of`` is what those steps repeat -- a transformer, a decoder. A mode is the
    authority on its own step count: a launcher's number is written for another mode.
    """
    row = row or {}
    own = row.get("default_steps")
    own = own if isinstance(own, int) and not isinstance(own, bool) and own > 0 else None
    where = f" ({row['steps_source']})" if row.get("steps_source") else ""
    of = row.get("steps_of")
    a.steps_of = str(of) if of else getattr(a, "steps_of", None)
    if getattr(a, "steps", None) is None:
        if own:
            a.steps = own
            return f"steps: {own}, the mode's own default{where}"
        a.steps = DEFAULT_STEPS
        return f"steps: {DEFAULT_STEPS}, Xe-Forge's default -- nothing said what this mode runs"
    if own and a.steps != own:
        return (
            f"steps: {a.steps} as asked -- WARNING: the mode's own default is {own}{where}; "
            "a profile of a step count nobody runs ranks the kernels for the wrong work"
        )
    return None


# The prompt a vision run uses when none is given: one fixed text, so captures of the same
# model on two frameworks, or two days, run the same work.
VISION_PROMPT = "A red fox standing in fresh snow at the edge of a pine forest, morning light"


def _add_workload_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--workload", default="text", choices=sorted(WORKLOADS),
                   help="what one measured run is: a text decoder's prefill and decode "
                   "steps, or a vision model's denoising steps at a resolution")  # fmt: skip
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--quantization", default="auto",
                   help="how the weights are quantized: auto (the checkpoint's own), the "
                   "framework's name for a scheme (fp8, awq, ...), a stored dtype (int8), or "
                   "<scheme>:<dtype> (awq:int4) -- the dtype is what the capture checks the "
                   "GEMMs read. The capture agent never picks this: it "
                   "changes the model's output quality, which only you can judge, and it "
                   "changes which kernels run -- so optimizing a quantized run and serving "
                   "an unquantized one tunes kernels you never execute")  # fmt: skip
    # text
    p.add_argument("--input-len", type=int, default=512, help="prompt tokens [text]")
    p.add_argument("--output-len", type=int, default=32, help="tokens generated [text]")
    # vision
    p.add_argument("--steps", type=int, default=None,
                   help="denoising steps [vision]. Unset: the mode's own default as the "
                   f"abilities sweep read it, else {DEFAULT_STEPS}. Set: used as given, with a "
                   "warning when the mode's own default differs")  # fmt: skip
    p.add_argument("--height", type=int, default=1024, help="image height [vision]")
    p.add_argument("--width", type=int, default=1024, help="image width [vision]")
    p.add_argument("--input-image", action="append", default=[], metavar="PATH",
                   help="an image the model takes as input [vision]: the one being edited, "
                   "or the first frame of a video. Repeatable -- some editing models take "
                   "several references. Its size decides the shapes the model runs at, so "
                   "it is part of what a capture is: a capture made with one image is not "
                   "a capture made with another")  # fmt: skip
    p.add_argument("--input-audio", action="append", default=[], metavar="PATH",
                   help="a sound file the model takes as input [vision]: what drives an "
                   "audio-conditioned video, or the clip being re-dubbed. Repeatable. Its "
                   "duration decides the frame count the model runs at, so like an input "
                   "image it is part of what the capture is")  # fmt: skip
    p.add_argument("--input-video", action="append", default=[], metavar="PATH",
                   help="a video the model takes as input [vision]: the clip being "
                   "regenerated, re-dubbed or used as a reference. Repeatable")  # fmt: skip
    p.add_argument("--input-mask", action="append", default=[], metavar="PATH",
                   help="a mask the model takes as input [vision]: which region to "
                   "generate (white) and which to keep (black), as an image or a video. "
                   "Its own kind, not an image or a video: a masked edit and a control "
                   "video both take a video, and only the mask tells them apart. With "
                   "--input, write it mask:PATH. Repeatable")  # fmt: skip
    p.add_argument("--output-kind", action="append", default=[],
                   choices=KINDS, metavar="KIND",
                   help="what the run expects back [vision]: the same kinds as the inputs. "
                   "Repeatable. The picture side is derived -- one frame is an image, several "
                   "are a video -- so this is for what no frame count implies: sound, a mask, "
                   "text. "
                   "With the inputs, it is what chooses the ability a run asks for")  # fmt: skip
    p.add_argument("--input", action="append", default=[], dest="input_any", metavar="PATH",
                   help="an input of any kind [vision], sorted into images, sound files and "
                   "videos by its suffix -- the same as the three flags above, without "
                   "having to say which. The kind is still recorded separately, because a "
                   "capture made with a sound file is not a capture made with an image: one "
                   "file's size sets the shapes the model runs at, another's duration sets "
                   "the frame count. An unknown suffix is an error, not a guess. A file "
                   "type cannot say a video is a mask, so a mask is written mask:PATH")  # fmt: skip
    p.add_argument("--frames", type=int, default=1,
                   help="frames to generate [vision]; 1 is a still image. A video model "
                   "may round this up -- LTX wants 8k+1 -- so record what actually ran")  # fmt: skip
    p.add_argument("--prompt", help=f"the text prompt [vision], default {VISION_PROMPT!r}. "
                   "Part of what a capture is, as the input images are")  # fmt: skip
    p.add_argument("--negative-prompt", help="the negative prompt [vision], for a pipeline "
                   "that takes one")  # fmt: skip


# What kind of input a file is. Read from the system's own mime database rather than a list
# kept here: a list of suffixes is a thing to maintain and to be wrong about, and this
# question already has an answer on every machine -- it even types an OpenEXR frame
# (image/aces). The kind has to be known before any agent runs, because the workload's
# identity and the ability a run asks for are both built from it at parse time, so asking a
# model to type a filename would be both slower and less certain than asking the OS.
def input_kind(path: str) -> str | None:
    """ "image", "audio" or "video" for ``path``, or None when the system cannot say."""
    import mimetypes

    mime = mimetypes.guess_type(str(path))[0]
    kind = (mime or "").split("/", 1)[0]
    return kind if kind in ("image", "audio", "video") else None


def sort_inputs(a) -> None:
    """Fold ``--input`` into the typed lists, so only the kinds are carried onward.

    One flag to pass and three fields recorded: the kind has to survive into the workload
    or two captures that ran different work compare as the same, and the capture agent is
    told "a sound file" where it was given a picture.
    """
    buckets = {"image": "input_image", "audio": "input_audio", "video": "input_video",
               "mask": "input_mask"}  # fmt: skip
    for path in getattr(a, "input_any", None) or []:
        # A role, not a file type: a mask is an image or a video, and its suffix says only
        # that. VACE was handed a control video and a mask video, both read as "video", and
        # two modes tied -- control-to-video and masked editing -- so the run refused.
        if str(path).startswith("mask:"):
            path, kind = str(path)[len("mask:") :], "mask"
        else:
            kind = input_kind(path)
        if kind is None:
            raise SystemExit(
                f"xe-forge: --input {path}: this machine's mime database does not call it an "
                "image, a sound file or a video. Say which with --input-image, --input-audio, "
                "--input-video or --input-mask"
            )
        field = buckets[kind]
        setattr(a, field, [*(getattr(a, field, None) or []), path])
    a.input_any = []


def input_modalities(a) -> list[str]:
    """The kinds this run gives the model, as the ability list spells them."""
    got = [k for k, f in (("image", "input_image"), ("audio", "input_audio"),
                          ("video", "input_video"), ("mask", "input_mask"))
           if getattr(a, f, None)]  # fmt: skip
    return got


def workload(a) -> dict:
    """The fields of ``a.workload``'s kind, and nothing else.

    Passing every field of every kind would be worse than useless: the capture agent would
    be told a text model generates 28 denoising steps, and the reuse check below would
    compare an output_len that no vision capture ever recorded.
    """
    out = {}
    for k in WORKLOADS[a.workload]:
        v = getattr(a, k, None)
        if k in INPUT_FIELDS:
            # Resolved and sorted: the same images given in another order, or by a relative
            # path, are the same work. Empty becomes None so a capture that never recorded
            # the field still matches -- the trap quantization already taught us.
            paths = getattr(a, INPUT_FIELDS[k], []) or []
            v = sorted(str(Path(x).resolve()) for x in paths) or None
        out[k] = v
    return out


def _model_id(name: str) -> str:
    """A model name reduced to what identifies the model, for comparison only.

    A Hugging Face cache path carries the repo id in a ``models--Org--Name`` component and
    ends in a commit hash, so neither the whole string nor its last component is the name:
    ``.../hub/models--Qwen--Qwen3.5-9B/snapshots/c202236...`` is ``Qwen/Qwen3.5-9B``. A
    plain directory (a Flux snapshot) has only its own name, which is the best available.
    """
    name = name.rstrip("/")
    parts = Path(name).parts
    for part in reversed(parts):
        if part.startswith("models--"):
            return part[len("models--") :].replace("--", "/").lower()
    # Only a filesystem path gets reduced to its last component. "Qwen/Qwen3.5-9B" is a
    # repo id, not a path, and cutting it to "Qwen3.5-9B" would lose the organisation.
    if name.startswith(("/", "./", "~")):
        return (parts[-1] if parts else name).lower()
    return name.lower()


def _input_match(want, have) -> bool:
    """Whether a recorded set of inputs is the one asked for, for any kind of input.

    A run asks with resolved paths; a launcher may honestly record a count instead -- the
    first video-input capture recorded ``input_videos: 1`` against a request holding the
    clip's path, and the comparison refused a capture that was already parsed at 99.6%.
    Neither form is wrong: the path identifies the file, the count identifies how much work
    there was. So paths are compared when both sides have them, and counts when either side
    only knows that much. Nothing (None, 0, []) means nothing on both sides.
    """

    def paths(value):
        # A count is not a path. Handed one, _image_paths would resolve the number itself
        # into a filename under the working directory and compare that.
        if isinstance(value, (bool, int)):
            return None
        return _image_paths(value)

    def count(value):
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        got = paths(value)
        return len(got) if got else 0

    a, b = paths(want), paths(have)
    if a is not None and b is not None:
        return a == b
    return count(want) == count(have)


def _image_paths(value) -> list[str] | None:
    """The image paths in a recorded or requested ``input_images``, resolved and sorted.

    A launcher is right to record more than a path -- a FLUX editing capture recorded
    ``{"path", "size": [4544, 2805], "mode": "RGB", "note": "the pipeline resizes to
    <=1024*1024 area"}``, which is exactly the kind of thing a reader wants. Comparing the
    whole structure refused that capture after it had already succeeded. The path is what
    identifies the input; the rest is description.
    """
    if not value:
        return None
    out = []
    for item in value if isinstance(value, list) else [value]:
        path = item.get("path") if isinstance(item, dict) else item
        if path:
            out.append(str(Path(str(path)).resolve()))
    return sorted(out) or None


def _same_workload(want: dict, have: dict) -> bool:
    """Whether a capture is of the workload asked for, comparing each field as it means."""
    for key in want:
        if key in INPUT_FIELDS:
            if not _input_match(want[key], have.get(key)):
                return False
        elif key in ("prompt", "negative_prompt"):
            # No prompt is written two ways and means one thing. The CLI leaves the field
            # None when it was not given; a launcher records the empty string it really
            # passed, because the pipeline wants a string. A fresh PixArt capture was
            # refused after it had already succeeded -- patch gate passed, 200 ops, 99.99%
            # attributed -- over None against ''.
            if (want[key] or None) != (have.get(key) or None):
                return False
        elif want[key] != have.get(key):
            return False
    return True


def _same_model(want: str, have: str | None) -> bool:
    """Whether two model names mean the same model.

    They often differ without disagreeing: pass a local snapshot directory and the capture
    agent records the canonical id it resolved to. A 9B run was refused for exactly that,
    after a good capture -- "capture of {'model': 'Qwen/Qwen3.5-9B'}, not
    {'model': '/data/.../models--Qwen--Qwen3.5-9B/snapshots/c202236...'}". A local Flux
    directory has the same shape.
    """
    if not have:
        return False
    # Deliberately strict about the organisation: comparing only the last segment would
    # make "Qwen/Qwen3.5-9B" and "meta-llama/Qwen3.5-9B" the same model. A wrong refusal
    # costs one re-capture; a wrong match optimizes against someone else's capture and says
    # nothing about it.
    return want == have or _model_id(want) == _model_id(have)


def _collect_outputs(run_dir: Path) -> None:
    """Gather what the model produced into ``outputs/``, for a person to look at.

    A vision patch and a vision kernel are both kept on measurements that say nothing about
    the picture, so the picture has to be easy to find. The launcher and each prove arm
    write theirs wherever suits them, which is no use for comparing before against after.

    Only the places a model writes are searched. Walking the run directory instead pulled in
    135 files, nearly all of them documentation images out of cloned kernel repositories --
    CUTLASS logos and oneDNN diagrams -- which is worse than collecting nothing.
    """
    out = run_dir / "outputs"
    places = [run_dir, run_dir / "raw"]
    places += sorted(run_dir.glob("prove/*"))
    places += sorted(run_dir.glob("prove/*/raw"))
    places += sorted(run_dir.glob("results/*/output"))
    seen: set[str] = set()
    for place in places:
        if not place.is_dir():
            continue
        for src in sorted(place.iterdir()):
            if src.suffix.lower() not in {".png", ".jpg", ".jpeg", ".mp4", ".wav"}:
                continue
            if not src.is_file() or src.stat().st_size < 1024:
                continue
            prefix = "" if place == run_dir else f"{place.parent.name}-{place.name}-"
            name = (prefix + src.name).replace(f"{run_dir.name}-", "")
            if name in seen:
                continue
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out / name)
            seen.add(name)
    if seen:
        print(
            f"run: {len(seen)} generated output(s) in {out} -- look at these before using "
            "any patch from this run"
        )


def capture(
    a, python: str, run_dir: Path, turns: int, repos: Path, refused: list | None = None
) -> tuple[int, str]:
    """(exit code, the interpreter the run continues under).

    The capture agent writes and runs a launcher; the tool's own verdict decides. When the
    framework lacks the model's architecture or an op, a patch agent establishes the patch
    first and capture runs again on the patched stack (``stack.json``), a few rounds at most.
    ``refused``: the problems the named read found in this launcher's last capture.
    """
    # runtime_keys: the launcher must record exactly the fields the reuse check reads back,
    # or a good capture is refused for a field it never wrote.
    context = {"model": a.model, "framework": a.framework, "cache": CACHE,
               "workload": a.workload, "runtime_keys": WORKLOADS[a.workload],
               "framework_notes": getattr(a, "framework_note", []) or [],
               **workload(a), "inputs": getattr(a, "inputs", None) or {},
               "precision": getattr(a, "precision", "auto"),
               "quantization": getattr(a, "quantization", "auto"),
               "kv_cache": getattr(a, "kv_cache", "auto"), "refused": refused or [],
               "ability": getattr(a, "ability", None),
               "ability_served": bool(getattr(a, "ability_served", False)),
               "steps_of": getattr(a, "steps_of", None)}  # fmt: skip
    for round_ in range(1, 4):
        got = _agent("capture", "frontend-capture.md.j2", context, run_dir, "captured.json",
                     python, turns)  # fmt: skip
        if got is None:
            return 1, python
        if got.get("fits") is False:
            print(f"capture: does not fit -- {got.get('reason', '')}", file=sys.stderr)
            return 3, python
        if got.get("unsupported") == "precision":  # a format this device has no kernel for
            print(f"capture: {a.framework} cannot run {got.get('what')} on this device -- "
                  f"{got.get('reason', '')}", file=sys.stderr)  # fmt: skip
            return 3, python
        if "unsupported" not in got:
            # What the agent reports is not the verdict: the tool checks raw/ again here.
            raw, out = str(run_dir / "raw"), str(run_dir / "capture.json")
            return _tool(python, "capture", "parse", raw, "-o", out), python
        print(f"capture: {a.framework} lacks {got['unsupported']} {got.get('what')} "
              f"({got.get('reason')}); a patch first", flush=True)  # fmt: skip
        work = run_dir / f"patch-{round_}"
        _note_missing(work, got["unsupported"], got.get("what"), got.get("reason"))
        # "missing" carries the KIND, not just the name: the reference a patch is measured
        # against depends on it (frontend-patch.md.j2). Without it the template could only
        # state the missing-op rule -- "the framework's own plain-torch path instead of your
        # new op" -- and a patch that added a whole pipeline had no op to switch off, so the
        # agent compared its new pipeline against the same new pipeline with SDPA attention.
        # That is not a baseline, and it is what runs/sglang-{pixart-sigma,cogvideox-2b}
        # reported as an op gain (0.945 and 1.038).
        ctx = {**context, "missing": got["unsupported"], "what": got.get("what"),
               "reason": got.get("reason"), "repos": repos,
               "reference": getattr(a, "reference", None), "ability_fallback": None,
               "abilities": str(a.abilities) if getattr(a, "abilities", None)
               else None}  # fmt: skip
        if (
            _agent("patch", "frontend-patch.md.j2", ctx, work, "patched.json", python, turns)
            is None
        ):
            return 1, python
        check = ["patch", "check", str(work), "--repos", str(repos), "--framework-python",
                 python, "--model", a.model, "--batch", str(a.batch), "--input-len",
                 str(getattr(a, "input_len", 0)), "--missing", got["unsupported"]]  # fmt: skip
        # An image or a video has no token to teacher-force, but it still has a reference:
        # `patch check` runs generate.sh a second time with XE_FORGE_NATIVE=1 -- the
        # framework's own plain-torch path for the same op -- and compares the two, stage by
        # stage, as well as timing both for the op gain. Pass --no-reference to skip it.
        if getattr(a, "reference_python", None):  # the framework's own has no GPU transformers
            check += ["--reference-python", a.reference_python]
        if "prompts" in context["inputs"]:
            check += ["--prompt-file", context["inputs"]["prompts"]["file"]]
        if str(context["precision"]).startswith(("float", "bfloat")):  # declared, not auto
            check += ["--precision", context["precision"]]
        if _tool(python, *check) != 0:  # the gate is the tool's, not the agent's word
            print(f"capture: the patch in {work} does not pass its check", file=sys.stderr)
            return 1, python
        python = json.loads((work / "patch.json").read_text())["python"]
        stack = run_dir / "stack.json"
        rounds = json.loads(stack.read_text())["patches"] if stack.is_file() else []
        stack.write_text(json.dumps({"python": python, "patches": [*rounds, str(work)]},
                                    indent=1) + "\n")  # fmt: skip
    print("capture: still unsupported after 3 patches", file=sys.stderr)
    return 1, python


def port_time(argv: list[str]) -> int:
    """``xe-forge port-time RUN_DIR``: time a port that was checked before timing existed.

    The port's check ran one short correctness pass. This makes its generate.sh honour
    XE_FORGE_TIMED=1 (one agent session, only if it does not yet) and then times the arms the
    check used -- the port, the reference arm, the served mode -- plus any further build of the
    port (``--arm optimized=<python>``: the port with an optimized kernel under it). The
    result goes into port/check.json "timing" and OUTCOME.md, as a check run with timing would
    have written it.
    """
    from types import SimpleNamespace

    from xe_forge.frontend import outcome
    from xe_forge.skills import patch as patch_skill

    p = argparse.ArgumentParser(prog="xe-forge port-time", allow_abbrev=False)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--framework-python", required=True,
                   help="the framework as it was before the port: runs the served mode")  # fmt: skip
    p.add_argument("--arm", action="append", default=[], metavar="NAME=PYTHON",
                   help="a further build of the port to time on its path. Repeatable")  # fmt: skip
    p.add_argument("--steps", type=int, help="default: the mode's own count (port/steps.json)")
    p.add_argument("--repeat", type=int, default=2, help="timed requests per arm (default 2)")
    p.add_argument("--no-served-mode", action="store_true",
                   help="skip the served-mode arm: when it is no fair pair (a decoder beside a "
                   "whole text-to-video run) or too large for this node")  # fmt: skip
    p.add_argument("--reference-arm", metavar="WHAT",
                   help="what generate.sh's XE_FORGE_NATIVE=1 arm runs, for a port whose check "
                   "named none (checked before the strong check existed): that arm is timed as "
                   "the reference. Ignored when check.json names one")  # fmt: skip
    p.add_argument("--max-turns", type=int, default=60)
    p.add_argument("--engine", default=os.environ.get("XE_FORGE_AGENT") or "claude",
                   choices=("claude", "codex", "dspy-agent"))  # fmt: skip
    a = p.parse_args(argv)
    _use_agent(a)
    run_dir = a.run_dir.resolve()
    work = run_dir / "port"
    check = _json_or_empty(work / "check.json")
    if not check.get("pass"):
        print(f"port-time: {work} holds no passed check; time a port only once it is correct",
              file=sys.stderr)  # fmt: skip
        return 1
    extra = {}
    for item in a.arm:
        name, eq, py = item.partition("=")
        if not eq or not name or name in ("port", "reference", "served_mode"):
            p.error(f"--arm {item!r}: write NAME=PYTHON, NAME not port/reference/served_mode")
        extra[name] = py
    steps = a.steps or (_json_or_empty(work / "steps.json").get("default_steps") or 0)
    if not isinstance(steps, int) or steps < 1:
        p.error("no --steps and port/steps.json holds no default_steps")
    arm = (check.get("official") or {}).get("arm") or a.reference_arm
    if arm and "XE_FORGE_NATIVE" not in (work / "generate.sh").read_text():
        p.error(f"--reference-arm: {work / 'generate.sh'} has no XE_FORGE_NATIVE=1 arm to time")
    base = check.get("baseline") or {}
    mode = base.get("mode") if base.get("ran") and not a.no_served_mode else None
    python = _json_or_empty(work / "patch.json").get("python") or a.framework_python
    if "XE_FORGE_TIMED" not in (work / "generate.sh").read_text():
        run = _json_or_empty(run_dir / "capture.json").get("run") or {}
        ctx = {"work": str(work), "framework": run.get("framework") or "the framework",
               "model": (run.get("model") or {}).get("name") or "the model", "reference_arm": arm,
               "baseline_mode": mode, "arms": sorted(extra.items())}  # fmt: skip
        got = _agent("port-time", "frontend-port-time.md.j2", ctx, work, "timed.json", python,
                     a.max_turns)  # fmt: skip
        if (
            got is None
            or got.get("error")
            or "XE_FORGE_TIMED" not in (work / "generate.sh").read_text()
        ):
            print(f"port-time: generate.sh was not made to time ({(got or {}).get('error')})",
                  file=sys.stderr)  # fmt: skip
            return 1
        extra.update({k: v for k, v in (got.get("wrappers") or {}).items() if k in extra})
    args = SimpleNamespace(timed_steps=steps, timed_repeat=a.repeat, reference_arm=arm,
                           baseline_mode=mode, framework_python=a.framework_python)  # fmt: skip
    record: dict = {}
    print(f"port-time: timing {', '.join(['port', *(['reference'] if arm else []), *(['served_mode'] if mode else []), *extra])} "
          f"at {steps} step(s), {a.repeat} timed request(s) each", flush=True)  # fmt: skip
    patch_skill._timing(args, work, python, record, extra)
    check["timing"] = record.get("timing")
    (work / "check.json").write_text(json.dumps(check, indent=1) + "\n")
    (work / "timing.json").write_text(json.dumps(check["timing"], indent=1) + "\n")
    prev = _json_or_empty(run_dir / "outcome.json")
    run = _json_or_empty(run_dir / "capture.json").get("run") or {}
    who = SimpleNamespace(model=prev.get("model") or (run.get("model") or {}).get("name"),
                          framework=prev.get("framework") or run.get("framework"),
                          ability=prev.get("mode"))  # fmt: skip
    path = outcome.write(run_dir, who, prev.get("exit_code"))
    print("\n".join(outcome._speed_lines({"kind": "mode", "timing": check["timing"]})))
    print(f"port-time: {work / 'timing.json'}; {path}")
    return 0


def _note_missing(work: Path, kind, what, reason) -> None:
    """work/missing.json: what the framework lacked that this patch adds (outcome.py reads it)."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "missing.json").write_text(json.dumps(
        {"kind": kind, "what": what, "reason": reason}, indent=1) + "\n")  # fmt: skip


def _list_modes(run_dir: Path, answer: dict, fit: list[dict], given, wanted) -> str:
    """The modes a run can name, written to run_dir/modes.txt and returned as text."""
    from xe_forge.frontend.abilities import describe

    rows = [r for r in answer.get("abilities") or [] if isinstance(r, dict)]
    head = (f"The modes that take {', '.join(given) or 'text only'} and return "
            f"{', '.join(wanted)}:")  # fmt: skip
    lines = [head, *(f"  {describe(r)}" for r in fit)] if fit else [
        f"No mode takes {', '.join(given) or 'text only'} and returns {', '.join(wanted)}. "
        "Every mode the sweep found:", *(f"  {describe(r)}" for r in rows)]  # fmt: skip
    lines.append('Name one with --mode "<name>", the name exactly as written: it is the entry '
                 "point in code, the same in every sweep. [served] means the framework runs it "
                 "already: nothing is ported, it is captured as it is.")  # fmt: skip
    text = "\n".join(lines)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "modes.txt").write_text(text + "\n")
    return text


def swept_abilities(a, run_dir: Path, turns: int) -> int:
    """0, having set ``a.abilities`` when a sweep was wanted and is now on disk.

    Default for a vision run that names the framework's source: what the framework serves of
    a model is not something a capture can discover -- a capture asks for what it can and
    passes, so an absent ability is silent. Cached on the trees' commits, because the answer
    is a reading of code rather than a measurement of a device, and a sweep costs about what
    a capture does.
    """
    if (
        a.workload != "vision"
        or getattr(a, "abilities", None)
        or not getattr(a, "target", None)
        or (run_dir / "capture.json").is_file()
    ):
        return 0
    from xe_forge.frontend.abilities import cache_path

    reference = getattr(a, "reference", None)
    reference_repo = getattr(a, "reference_repo", None)
    cached = cache_path(CACHE, a.model, a.framework, a.target, reference or "")
    if cached.is_file():
        from xe_forge.frontend.abilities import name_problems
        from xe_forge.skills.abilities import roots as name_roots

        roots = _sweep_roots(cached.parent / cached.stem, reference, Path("repos"), a.target)
        bad = name_problems(json.loads(cached.read_text()),
                            name_roots(roots, a.framework_python))  # fmt: skip
        if bad:
            # Written before mode names were entry points: names nobody can name ahead.
            stale = cached.with_suffix(".unnamed.json")
            cached.replace(stale)
            print(f"run: the cached sweep {stale} names {len(bad)} mode(s) not by the rule "
                  f"({bad[0]}); sweeping again", flush=True)  # fmt: skip
    if cached.is_file():
        print(f"run: the ability sweep is cached -- {cached}", flush=True)
    else:
        sweep = ["abilities", "-o", str(cached.parent / cached.stem), "--model", a.model,
                 "--framework", a.framework, "--framework-python", a.framework_python,
                 "--target", a.target, "--max-turns", str(turns)]  # fmt: skip
        if reference:
            sweep += ["--reference", reference]
        elif reference_repo:
            sweep += ["--reference-repo", reference_repo]
        if main(sweep) != 0:
            print("run: the ability sweep did not hold", file=sys.stderr)
            return 1
        answer = cached.parent / cached.stem / "abilities.json"
        cached.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(answer, cached)
    a.abilities = cached
    return 0


def _sweep_roots(out: Path, reference, repos: Path, target) -> list[str]:
    """The trees a sweep in ``out`` read: where its mode names' modules are.

    A reference given is read where it is. One the sweep cloned went to ``repos``, which the
    agent resolves from its own working directory -- ``out/sweep`` or ``out/verify``, or
    ``out`` for a single session -- not from this process's.
    """
    found = [str(reference)] if reference else []
    if Path(repos).is_absolute():
        found.append(str(repos))
    else:
        found += [str(Path(out) / d / repos) for d in ("sweep", "verify", ".")]
    return [*found, str(target)]


def port(a, python: str, run_dir: Path, turns: int, repos: Path) -> tuple[int, str]:
    """(exit code, the interpreter the run continues under): add one ability, before capture.

    The patch step inside ``capture`` is reactive -- it fires when the capture agent reports
    the framework cannot run something. An ability is not that: the framework runs the model,
    and serves a different mode of it, so a capture of the mode it does serve succeeds and
    measures the wrong workload. Nothing in a capture can notice. So this runs first, from a
    row of an ``xe-forge abilities`` answer that a person picked, and hands the capture a
    patched stack the same way a patch round does (``stack.json``).
    """
    work = run_dir / "port"
    stack = run_dir / "stack.json"
    wrote = _json_or_empty(work / "patched.json")
    split_pending = wrote.get("phase") == "write" and not (work / "validated.json").is_file()
    recheck = False
    if (work / "patch.json").is_file() and not split_pending:
        # Already ported in an earlier run of this directory: one session, or both halves.
        # The step count it was ported for still holds, or the capture runs another workload.
        if note := resolve_steps(a, _json_or_empty(work / "steps.json")):
            print(f"port: {note}", flush=True)
        stacked = _json_or_empty(stack).get("patches") or []
        if _json_or_empty(work / "check.json").get("pass") is True and str(work) in stacked:
            return 0, json.loads((work / "patch.json").read_text())["python"]
        # Written and judged, but the gate never said yes -- it failed, or died writing its
        # record (a numpy bool, after a 2.5 h SGLang port). Passing it through would capture
        # a patch nothing checked; re-running the sessions would pay for the port twice. So
        # only the check runs again.
        recheck = True
        print(f"port: {work} was written and judged, but its check never passed; checking "
              "it again", flush=True)  # fmt: skip

    from xe_forge.frontend.abilities import describe, fits, output_kinds

    row = {}
    if getattr(a, "abilities", None):
        answer = json.loads(Path(a.abilities).read_text())
        # Declared kinds are what the run delivers and match exactly; a kind derived from
        # the frame count says nothing about sound and matches "at least".
        given, wanted = input_modalities(a), output_kinds(a)
        fit = fits(answer, given, wanted, exact_outputs=bool(getattr(a, "output_kind", None)))
        if not a.ability:
            # Nothing named: the run lists the modes these kinds fit and stops. It does not
            # choose: two modes with the same kinds differ in what kinds do not carry, and
            # the next step patches a framework for the one chosen.
            listing = _list_modes(run_dir, answer, fit, given, wanted)
            print(f"port: no --mode named.\n{listing}", file=sys.stderr)
            return 2, python
        else:
            # A mode's name is its entry point in code (abilities.NAME_RE), the same in every
            # sweep of these trees, so it is matched exactly -- a part of a name, or a guess
            # among near names, would patch a framework for a mode nobody named.
            all_rows = [r for r in answer.get("abilities") or [] if isinstance(r, dict)]
            rows = [r for r in all_rows if str(r.get("name")) == a.ability.strip()]
            if len(rows) != 1:
                listing = _list_modes(run_dir, answer, fit, given, wanted)
                what = "is no mode's name" if not rows else f"names {len(rows)} modes"
                print(f"port: {a.ability!r} {what} in {a.abilities} (names are matched exactly)."
                      f"\n{listing}", file=sys.stderr)  # fmt: skip
                return 1, python
            a.ability = rows[0].get("name") or a.ability
            row = rows[0]
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "mode.json").write_text(json.dumps(
                {"mode": a.ability, "row": row, "fits_kinds": row in fit,
                 "inputs": given, "outputs": wanted}, indent=1) + "\n")  # fmt: skip
            if row not in fit:
                # Named by hand, so it runs -- but say so: the inputs given may not be what
                # this mode reads, and an input it ignores is a silent wrong workload.
                print(f"port: warning: {a.ability} does not take {given or ['text']} and return "
                      f"{wanted} as the sweep reads it -- {describe(row)}", flush=True)  # fmt: skip
            if row.get("state") == "served":
                a.ability_served = True
                print(f"port: {a.ability} is already served by {a.framework}: nothing to port, "
                      "it is captured as it is", flush=True)  # fmt: skip
                return 0, python
    # Before the context: the port, its check and the capture all run this many steps.
    if a.workload == "vision":
        if note := resolve_steps(a, row):
            print(f"port: {note}", flush=True)
        work.mkdir(parents=True, exist_ok=True)
        (work / "steps.json").write_text(json.dumps(
            {k: row.get(k) for k in ("default_steps", "steps_of", "steps_source")},
            indent=1) + "\n")  # fmt: skip
    # The row's own findings, verbatim, so the agent follows them instead of re-deriving
    # them -- and re-checks them, since a swept row's citations are not always sound.
    why = [f"the reference serves it at {row.get('reference')}" if row.get("reference") else
           "the reference serves it; this framework has no path for it"]  # fmt: skip
    if row.get("missing_inputs"):
        why.append("inputs it has nowhere: " + ", ".join(map(str, row["missing_inputs"])))
    if row.get("needs_weights") and str(row["needs_weights"]).lower() not in ("none", "no"):
        why.append(f"weights it needs: {row['needs_weights']}")
    if row.get("target_seams"):
        why.append("seams a previous read named (check them): "
                   + ", ".join(map(str, row["target_seams"])))  # fmt: skip
    if row.get("citations_suspect"):
        why.append("that read's citations were found unsound once: trust none of them unread")
    context = {"model": a.model, "framework": a.framework, "cache": CACHE,
               "workload": a.workload, "runtime_keys": WORKLOADS[a.workload],
               "framework_notes": getattr(a, "framework_note", []) or [],
               **workload(a), "inputs": getattr(a, "inputs", None) or {},
               "precision": getattr(a, "precision", "auto"),
               "quantization": getattr(a, "quantization", "auto"),
               "kv_cache": getattr(a, "kv_cache", "auto"), "refused": [],
               "missing": "ability", "what": a.ability, "reason": "; ".join(why),
               "steps_of": getattr(a, "steps_of", None),
               "repos": repos, "reference": getattr(a, "reference", None),
               "ability_fallback": row.get("fallback_serves"),
               "abilities": str(a.abilities) if getattr(a, "abilities", None)
               else None}  # fmt: skip
    if not recheck:
        print(f"port: {a.framework} does not serve {a.ability}; a patch first", flush=True)
    _note_missing(work, "mode", a.ability, "; ".join(why))
    # Two sessions, not one. Judging the patch -- wiring a reference arm, running it,
    # comparing -- is the long end of the work, and done by the session that wrote the
    # patch it carries everything that session read: in the LTX-2.5 A2V port it ran at
    # 315k-456k tokens of context, re-read on every step, about half the port's $18.91.
    # The writer hands a short summary (patched.json "handoff") to a validator that starts
    # small, as the abilities sweep hands a digest to its verify pass.
    if not split_pending and not recheck:
        if _agent("port", "frontend-patch.md.j2", {**context, "phase": "write"}, work,
                  "patched.json", python, turns) is None:  # fmt: skip
            return 1, python
        wrote = _json_or_empty(work / "patched.json")
    # agent.run starts each session with a fresh session.log and prompt.md; keep the
    # writer's under their own names, for the record and for the cost of each half.
    for name, kept in (("session.log", "session-write.log"), ("prompt.md", "prompt-write.md")):
        if (work / name).is_file() and not (work / kept).is_file():
            (work / name).rename(work / kept)
    patch = _json_or_empty(work / "patch.json")
    from xe_forge.frontend.abilities import checked_outputs

    vctx = {**context, "handoff": json.dumps(wrote.get("handoff") or {}, indent=1),
            "outputs": checked_outputs(a),
            "baseline_mode": row.get("extends"),
            "repo": patch.get("repo", "<see patch.json>"),
            "base": patch.get("base", "<see patch.json>")}  # fmt: skip
    if recheck:
        judged = _json_or_empty(work / "validated.json") or None
    else:
        print(f"port: patch written; a second session judges it ({work / 'validated.json'})",
              flush=True)  # fmt: skip
        judged = _agent("port-validate", "frontend-port-validate.md.j2", vctx, work,
                        "validated.json", python, turns)  # fmt: skip
    if judged is None:
        return 1, python
    check = ["patch", "check", str(work), "--repos", str(repos), "--framework-python", python,
             "--model", a.model, "--batch", str(a.batch), "--input-len",
             str(getattr(a, "input_len", 0)), "--missing", "ability"]  # fmt: skip
    # Not --no-reference: an ability has no arm that could run it before, but it does have a
    # gate -- `patch check --missing ability` runs generate.sh with XE_FORGE_CONDITION=0, the
    # same workload without the new input, and fails a patch whose output does not change.
    if "prompts" in context["inputs"]:
        check += ["--prompt-file", context["inputs"]["prompts"]["file"]]
    if str(context["precision"]).startswith(("float", "bfloat")):
        check += ["--precision", context["precision"]]
    # The agent says when nothing on this card could judge its patch, and why. The flow goes
    # on -- an unjudgeable ability is still worth having -- but the record carries the reason
    # and validated=false, so it cannot later be read as a patch that passed.
    # The validator decides whether anything could judge it; the writer never tried.
    answered = {**_json_or_empty(work / "patched.json"), **judged}
    check += ["--outputs", *checked_outputs(a)]
    if answered.get("reference_unavailable"):
        check += ["--reference-unavailable", str(answered["reference_unavailable"])]
        print(f"port: nothing here can judge it -- {answered['reference_unavailable']}",
              flush=True)  # fmt: skip
    elif answered.get("reference_arm"):
        # The validator's own check compared against this arm and wrote check.json; this one
        # must too, or it overwrites that record with the weak check alone.
        check += ["--reference-arm", str(answered["reference_arm"])]
        # The served mode this ability extends, as the sweep named it: the baseline the
        # strong check is measured against. Chosen from the list, not by the agent.
        if row.get("extends"):
            check += ["--baseline-mode", str(row["extends"])]
    # The speed of the port against the arm that judged it, at the mode's own step count
    # (the check runs are 1 step and load-dominated). Report only, recorded in check.json.
    if a.workload == "vision" and getattr(a, "steps", None):
        check += ["--timed-steps", str(a.steps)]
    # The settings the user gave, checked on the port's own output: a mode that takes the
    # frame count but is not given it derives one, and the capture refuses that hours later.
    if a.workload == "vision":
        for name in ("frames", "height", "width"):
            if getattr(a, name, None):
                check += [f"--{name}", str(getattr(a, name))]
    if _tool(python, *check) != 0:
        print(f"port: the patch in {work} does not pass its check", file=sys.stderr)
        return 1, python
    python = json.loads((work / "patch.json").read_text())["python"]
    rounds = json.loads(stack.read_text())["patches"] if stack.is_file() else []
    stack.write_text(json.dumps({"python": python, "patches": [*rounds, str(work)]},
                                indent=1) + "\n")  # fmt: skip
    return 0, python


def name_and_read(a, cap, run_dir: Path, python: str, turns: int, repos: Path) -> tuple[int, str]:
    """Name the capture's ops, then re-read it with the names: the tool's verdict decides. A
    capture the named read refuses goes back once to the capture agent -- the namer saw those
    problems (bound) and cannot change what was captured -- and its new capture is named again.
    """
    from xe_forge.frontend import ir

    capture_path, names = run_dir / "capture.json", run_dir / "names.json"
    for attempt in (1, 2):
        if names.is_file() and json.loads(names.read_text()).get("capture") != _stamp(cap):
            print(f"run: {names} was written for another capture; naming again", file=sys.stderr)
            names.unlink()
        if not names.is_file():
            # A capture.json a previous names.json annotated would show the namer its own old
            # answers (an op's "gemm" as given) and it would leave them out: name a clean one.
            if any("named" in o.framework_meta for o in cap.ops):
                if _tool(python, "capture", "parse", str(run_dir / "raw"), "-o", str(capture_path)):
                    return 1, python
                cap = ir.load(capture_path)
            name(capture_path, run_dir, python, turns, repos, a.name_coverage, a.calibration,
                 cap=cap)  # fmt: skip
            if not names.is_file():
                print("run: no names.json; the ops stay unnamed", file=sys.stderr)
                return 0, python
        problems: list = []
        parse = ["capture", "parse", str(run_dir / "raw"), "-o", str(capture_path)]
        if _tool(python, *parse, "--names", str(names), problems=problems) == 0:
            return 0, python
        if attempt == 2 or not problems:
            break
        print("run: the named capture is refused; back to the capture agent", file=sys.stderr)
        if (run_dir / "session.log").is_file():  # the refused capture's, kept
            (run_dir / "session.log").replace(run_dir / "session-refused.log")
        code, python = capture(a, python, run_dir, turns, repos, refused=problems)
        names.unlink()  # its stamp does not see a changed launcher: name the new capture
        if code != 0:
            return (code if code > 0 else 1), python
        cap = ir.load(capture_path)
    print("run: re-reading the capture with names.json failed", file=sys.stderr)
    return 1, python


def capture_rows(a, run_dir: Path, python: str) -> tuple[Path | None, str | None]:
    """The run's other rows: the launcher rerun at each, no agent, every capture read with
    the anchor's names.json, then merged (``rows.merge``). (The merged capture, else None;
    the launcher's problem for the capture agent when it did not run at a row's size.)"""
    from xe_forge.frontend import ir, rows
    from xe_forge.skills.capture import _sha256

    launcher, names = run_dir / "launcher" / "run.sh", run_dir / "names.json"
    caps = [ir.load(run_dir / "capture.json")]
    for i, row in enumerate(a.rows[1:], 2):
        out = run_dir / "rows" / f"{i:02d}"
        raw, path = out / "raw", out / "capture.json"
        parse = ["capture", "parse", str(raw), "-o", str(path)]
        parse += ["--names", str(names)] if names.is_file() else []
        # a row this launcher captured at this size is kept; read again, names.json may be new
        run = json.loads((raw / "run.json").read_text()) if (raw / "run.json").is_file() else {}
        rt = run.get("runtime") or {}
        if run.get("launcher_sha256") != _sha256(launcher) or any(
            rt.get(k) != row[k] for k in rows.KEYS
        ):
            env = {f"XF_{k.upper()}": str(row[k]) for k in rows.KEYS}
            if _tool(sys.executable, "capture", "run", str(launcher), "-o", str(raw),
                     FRAMEWORK_PYTHON=python, **env):  # fmt: skip
                print(f"run: row {i} {row} did not capture", file=sys.stderr)
                return None, None
        if _tool(python, *parse):  # the interpreter the anchor was read under: its schemas
            print(f"run: row {i} {row}: its capture is refused", file=sys.stderr)
            return None, None
        caps.append(ir.load(path))
        if not rows.ran(caps[-1], row):
            got = {k: (caps[-1].run.get("runtime") or {}).get(k) for k in rows.KEYS}
            env = " ".join(f"XF_{k.upper()}={row[k]}" for k in rows.KEYS)
            return None, (f"run with {env} set, the launcher recorded runtime {got}: it must "
                          "run at those sizes and record them")  # fmt: skip
    merged = rows.merge(caps, a.rows)
    return ir.dump(merged, run_dir / "rows" / "capture.json"), None


def recapture(run_dir: Path, out_dir: Path, python: str) -> int:
    """Re-run the cached launcher under ``python``'s venv, then parse; no agent. The tools
    run here: the stack's interpreter need not import them."""
    from xe_forge.frontend.prove import PARSE_REFUSED

    launcher = str(run_dir / "launcher" / "run.sh")
    code = _tool(sys.executable, "capture", "run", launcher, "-o", str(out_dir / "raw"),
                 FRAMEWORK_PYTHON=python)  # fmt: skip
    if code:
        return code
    parse = ["capture", "parse", str(out_dir / "raw"), "-o", str(out_dir / "capture.json")]
    return PARSE_REFUSED if _tool(sys.executable, *parse) else 0


def name(
    capture_path: Path,
    run_dir: Path,
    python,
    max_turns: int,
    repos: Path,
    coverage: float,
    calibration: Path | None = None,
    cap=None,
) -> Path | None:
    """Run the naming agent over the costliest ops; the written names.json, or None."""
    from xe_forge.frontend import ir, naming
    from xe_forge.frontend.canonical import _named_dims as named_dims
    from xe_forge.frontend.canonical import arg_label

    cap = cap or ir.load(capture_path)
    work = run_dir / "name"
    work.mkdir(parents=True, exist_ok=True)
    total = sum(op.device_us for op in cap.ops) or 1.0
    by_key: dict[str, list] = {}
    for op in cap.ops:
        by_key.setdefault(op.framework_meta.get("name_key", op.framework_op), []).append(op)
    ranked = sorted(by_key.items(), key=lambda kv: -sum(o.device_us for o in kv[1]))
    listing, covered = {}, 0.0
    for key, ops in ranked:
        if covered >= coverage:
            break
        us = sum(o.device_us for o in ops)
        covered += us / total
        top = max(ops, key=lambda o: o.device_us)
        kernels: dict[str, float] = {}
        for o in ops:
            for sym, k_us in o.kernel_symbols.items():
                kernels[sym] = round(kernels.get(sym, 0.0) + k_us, 3)
        listing[key] = {
            "framework_op": top.framework_op,
            "owner": top.framework_meta.get("owner"),
            "share": round(us / total, 4),
            "calls": sum(o.calls for o in ops),
            "kernels": dict(sorted(kernels.items(), key=lambda kv: -kv[1])),
            "args": [
                {
                    "name": arg_label(top, i),
                    **(
                        {"shape": a.shape, "dtype": a.dtype}
                        if a
                        else {"value": top.scalars[i] if i < len(top.scalars) else None}
                    ),
                }
                for i, a in enumerate(top.args)
            ],
            "call_site": top.call_site,
            **({"gemm": top.framework_meta["gemm"]} if top.framework_meta.get("gemm") else {}),
            "dims": named_dims(top),
            "shapes": _shapes(ops),  # what the namer reads; its costs are checked on all
        }
    (work / "ops.json").write_text(json.dumps(listing, indent=1) + "\n")
    model = cap.run.get("model") or {}
    (work / "config.json").write_text(json.dumps(model.get("config") or {}, indent=1) + "\n")
    from xe_forge.frontend import calibrate
    from xe_forge.models import DSL

    calib = json.loads(calibration.read_text()) if calibration else None
    context = {
        "model": model.get("name"),
        "framework": cap.run.get("framework"),
        "coverage": f"{covered:.0%}",
        "repos": repos,
        "routes": naming.ROUTES,
        "rows": naming.ROWS,
        "dsls": [d.value for d in DSL],
        "calibration": calib and {**calib, "matmul_tflops": calibrate.peaks(calib)[1]},
        "bound_cmd": shlex.join(
            [
                "xe-forge-skill",
                "bound",
                str(capture_path),
                "--names",
                str(work / "names.json"),
                "--ops",
                str(work / "ops.json"),
                "--repos",
                str(repos),
            ]
            + (["--calibration", str(calibration)] if calibration else [])
        ),
    }
    answer = _agent("name", "frontend-name.md.j2", context, work, "names.json", python, max_turns)
    if answer is None:
        return None
    answer, problems = naming.keep_valid(answer, listing, repos)
    if problems:
        what = "not usable" if answer is None else "entries left unnamed or fields dropped"
        print(f"name: {what} ({len(problems)} problems):", file=sys.stderr)
        for line in problems[:20]:
            print(f"  {line}", file=sys.stderr)
    if answer is None:
        return None
    # A stated cost is a lower bound, so one above a measured call is wrong.
    from xe_forge.frontend.analyze import NOISE

    every = {k: {"shapes": _shapes(by_key[k], top=None)} for k in listing}
    wrong = naming.refuted(answer, every, calib, NOISE)
    for k, sub, why in wrong:
        print(f"name: cost dropped for {k}{f' [{sub}]' if sub else ''}: {why}", file=sys.stderr)
    naming.drop_costs(answer, wrong)
    missing = [k for k in listing if k not in answer["ops"]]
    if missing:
        print(f"name: {len(missing)} ops left unnamed: {', '.join(missing[:5])}", file=sys.stderr)
    answer["capture"] = _stamp(cap)
    path = run_dir / "names.json"
    path.write_text(json.dumps(answer, indent=1) + "\n")
    return path


def _stamp(cap) -> dict:
    """The capture's model, framework and runtime, to tie a names.json to it."""
    run = cap.run
    return {
        "model": (run.get("model") or {}).get("name"),
        "framework": run.get("framework"),
        "runtime": {k: v for k, v in (run.get("runtime") or {}).items() if not isinstance(v, dict)},
    }


# ── analyze ────────────────────────────────────────────────────────────────


def _add_analyze_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--top", type=int, default=3, help="kernels to optimize")
    p.add_argument("--min-gain", type=float, default=0.005, help="smallest share worth it")
    p.add_argument("--calibration", type=Path, help="xe-forge calibrate output")


def analyze(capture_path: Path, out_dir: Path, a: argparse.Namespace, weights=None) -> Path:
    from xe_forge.frontend import analyze as an
    from xe_forge.frontend import ir, manifest

    cap = ir.load(capture_path)
    calib = json.loads(a.calibration.read_text()) if a.calibration else None
    result = an.analyze(cap, top=a.top, min_gain=a.min_gain, calibration=calib)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis.json").write_text(json.dumps(result.as_dict(), indent=1) + "\n")
    path = manifest.emit(result, cap, capture_path, out_dir, weights)
    enabled = [e for e in result.entries if e.enabled]
    if cap.run.get("counters"):
        print(f"analyze: counters cover {result.options['counters_pct']}% of device time")
    for d in result.options["unpeaked"]:
        print(f"analyze: {d} has no matmul peak in the calibration; bounded at the fastest")
    print(
        f"analyze: {len(cap.workloads)} workloads -> {len(result.entries)} kernels, "
        f"{len(enabled)} enabled ({', '.join(e.name for e in enabled) or 'none'}) -> {path}"
    )
    return path


def inputs(manifest_path: Path, run_dir: Path, a, python, turns, repos) -> dict:
    """{kernel: {shape: weight}} for each enabled kernel whose trial shapes the inputs
    agent chose and ``inputs check`` passed; the others are not optimized."""
    from xe_forge.frontend import manifest
    from xe_forge.skills import inputs as tool

    m = manifest.load(manifest_path)
    kernels = [e for e in m["kernels"] if e.get("enabled") and e.get("record")]
    if not kernels:
        return {}
    work = run_dir / "inputs"
    work.mkdir(parents=True, exist_ok=True)
    check = ["xe-forge-skill", "inputs", "check", str(work / "inputs.json"), "--manifest",
             str(manifest_path)]  # fmt: skip
    ctx = {"model": a.model, "framework": a.framework, "repos": repos,
           "check_cmd": shlex.join(check), "kernels": kernels}  # fmt: skip
    answer = _agent("inputs", "frontend-inputs.md.j2", ctx, work, "inputs.json", python, turns)
    problems, _ = tool.check(answer if isinstance(answer, dict) else {}, m)  # the tool's verdict
    for kernel, bad in problems.items():
        print(f"inputs: {kernel} not optimized: {'; '.join(bad)}", file=sys.stderr)
    passed = [e["name"] for e in kernels if e["name"] not in problems]
    return tool.weights(answer, passed) if passed else {}


# ── optimize ───────────────────────────────────────────────────────────────


def xe_forge_command(entry: dict, variant: str, repo: Path, workspace: Path, opts) -> list[str]:
    cmd = [
        sys.executable, "-m", "xe_forge.cli",
        "--engine", opts.engine,
        "--auto-launch",
        "--dsl", entry["dsl"],
        "--device", opts.device,
        "--workspace", str(workspace),
        "--max-turns", str(opts.max_turns),
        "--name", entry["name"],
        "--kernel-repo", str(repo),
        "--spec", entry["spec"],
        "--variant", variant,
        "--unitrace",  # device timing, ComputeBasic and EU stall per trial; --no-unitrace wins
    ]  # fmt: skip
    if entry.get("record"):
        cmd += ["--dataset-record", entry["record"]]
    if entry.get("target") == "library":
        cmd += ["--target", "library"]
    if entry.get("reference"):  # a fusion: its chain of ops as PyTorch
        cmd += ["--reference", entry["reference"]]
    for r in entry.get("integration_repos") or []:
        cmd += ["--integration-repo", r]
    if getattr(opts, "stack_python", None):
        cmd += ["--stack-python", opts.stack_python]
    if entry["dsl"] == "sycl" and opts.compiler_flags:
        cmd += ["--compiler-flags", opts.compiler_flags.replace("{kernel_repo}", str(repo))]
    return cmd + list(opts.passthrough)


def optimize(manifest_path: Path, run_dir: Path, opts) -> list[tuple[str, str]]:
    """One Xe-Forge run per enabled (kernel, variant), in sequence; returns the pairs."""
    from xe_forge.frontend import manifest

    data = manifest.load(manifest_path)
    repos_dir = Path(opts.kernel_repos).resolve() if opts.kernel_repos else REPO_DIR.parent
    ws_root = run_dir / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    from xe_forge import agent_cli as agents

    cli = agents.BACKENDS.get(opts.engine)
    if cli and shutil.which(cli.binary) is None:
        raise SystemExit(f"optimize: --engine {opts.engine} needs the {cli.binary!r} CLI on PATH")
    rest = list(opts.passthrough)
    unitrace = rest[rest.index("--unitrace-bin") + 1] if "--unitrace-bin" in rest[:-1] else (
        os.environ.get("UNITRACE_BIN", "unitrace"))  # fmt: skip
    if "--no-unitrace" not in rest and shutil.which(unitrace) is None:
        raise SystemExit(f"optimize: profiling needs unitrace ({unitrace!r} not found); "
                         "set UNITRACE_BIN, or pass -- --no-unitrace")  # fmt: skip

    pairs = []
    for entry in data["kernels"]:
        key = manifest.key(entry)
        if not entry.get("enabled") or (opts.only and not {entry["name"], key} & set(opts.only)):
            continue
        for variant in entry["variants"][:1]:  # the heaviest; the spec's weights score all
            pairs.append((key, variant))
            workspace = ws_root / f"{key}__{variant}"
            status_path = manifest.sidecar(workspace, ".status.json")
            done = json.loads(status_path.read_text()) if status_path.is_file() else {}
            if done.get("exit_code") == 0 and workspace.is_dir():
                print(f"optimize: {entry['name']} ({variant}) ran before in {workspace}; "
                      "kept (remove it to run again)")  # fmt: skip
                continue
            repo = manifest.resolve_repo(entry["repo"], repos_dir)
            if not repo.is_dir():
                status = {"skipped": f"kernel repo not found: {repo}"}
                status_path.write_text(json.dumps(status, indent=1) + "\n")
                print(f"optimize: {entry['name']} ({variant}): {status['skipped']}")
                continue
            cmd = xe_forge_command(entry, variant, repo, workspace, opts)
            log = manifest.sidecar(workspace, ".log")
            print(
                f"optimize: {entry['name']} ({variant}) -> {workspace}\n  {shlex.join(cmd)}",
                flush=True,
            )
            started = time.time()
            with open(log, "w") as f:
                code = subprocess.call(
                    cmd, cwd=REPO_DIR, stdout=f, stderr=subprocess.STDOUT, env=_session_env()
                )
            status = {
                "exit_code": code,
                "seconds": round(time.time() - started, 1),
                "command": shlex.join(cmd),
                "log": str(log),
                "repo": _git_revision(repo),
            }
            status_path.write_text(json.dumps(status, indent=1) + "\n")
            print(
                f"optimize: {entry['name']} ({variant}) exit {code} in {status['seconds']}s; log {log}"
            )
    return pairs


# ── fuse ───────────────────────────────────────────────────────────────────


def fuse(capture_path: Path, run_dir: Path, a, python, turns, repos) -> Path | None:
    """The optional fusion step (frontend/fuse.py), under ``run_dir/fuse``: its own
    manifest, inputs, workspaces and results; returns their SUMMARY.md, or None."""
    from xe_forge.frontend import collect, ir, manifest, prove
    from xe_forge.frontend import fuse as fusion
    from xe_forge.models import DSL
    from xe_forge.skills import fuse as tool

    work = run_dir / "fuse"
    work.mkdir(parents=True, exist_ok=True)
    try:
        stacked = fusion.stack(prove.winners(run_dir / "results"), work / "stacked")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"fuse: the winning patches do not stack: {exc}", file=sys.stderr)
        return None
    results = run_dir / "results" / "summary.json"
    check = ["xe-forge-skill", "fuse", "check", str(work / "fusions.json"), "--capture",
             str(capture_path), "--results", str(results)]  # fmt: skip
    ctx = {"model": a.model, "framework": a.framework, "run_dir": run_dir,
           "capture": capture_path, "stacked": stacked, "repos": repos,
           "dsls": [d.value for d in DSL], "check_cmd": shlex.join(check),
           "rows": len(a.rows) if len(a.rows) > 1 else 0}  # fmt: skip
    answer = _agent("fuse", "frontend-fuse.md.j2", ctx, work, "fusions.json", python, turns)
    if not answer or not answer.get("fusions"):
        print(f"fuse: none proposed: {(answer or {}).get('why', 'no answer')}")
        return None
    cap = ir.load(capture_path)
    problems, passed = tool.check(answer, cap, tool.wins(results), work)  # the tool's verdict
    for p in problems:
        print(f"fuse: dropped: {p}", file=sys.stderr)
    if not passed:
        return None
    found = fusion.analysis(passed, cap, work, a.fuse_top, a.min_gain)
    path = manifest.emit(found, cap, capture_path, work)
    path = manifest.emit(
        found, cap, capture_path, work, inputs(path, work, a, python, turns, repos)
    )
    print(f"fuse: {len(passed)} passed, enabled: "
          f"{', '.join(e.name for e in found.entries if e.enabled) or 'none'} -> {path}")  # fmt: skip
    pairs = optimize(path, work, a)
    return collect.collect(work, manifest.load(path), pairs)


def _session_env() -> dict:
    """This interpreter's bin first on PATH: the session's ``python`` and ``xe-forge-skill``
    are then the ones running it, however ``run`` itself was started."""
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])
    return env


def _git_revision(repo: Path) -> dict:
    """Which code a kernel was optimized in: the clone's origin and HEAD, dirty or not."""

    def git(*args):
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    return {
        "path": str(repo),
        "url": git("remote", "get-url", "origin"),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def _add_optimize_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--engine", default=os.environ.get("XE_FORGE_AGENT") or "claude",
        choices=("claude", "codex", "dspy-agent"),
        help="the agent CLI (claude, codex) for every agent of the run, or dspy-agent for the "
        "kernels (default: $XE_FORGE_AGENT, else claude)",
    )  # fmt: skip
    p.add_argument("--device", default="xpu")
    p.add_argument("--max-turns", type=int, default=80)
    p.add_argument("--only", nargs="*", help="kernel names to run (default: every enabled)")
    p.add_argument(
        "--kernel-repos",
        help="directory holding the kernel repositories (default: beside this checkout)",
    )
    p.add_argument(
        "--compiler-flags",
        default=os.environ.get("XE_FORGE_SYCL_FLAGS"),
        help="SYCL compile flags for sycl entries; {kernel_repo} expands (env XE_FORGE_SYCL_FLAGS)",
    )


# ── entry ──────────────────────────────────────────────────────────────────


def _use_agent(a) -> None:
    """``--engine claude|codex`` drives the frontend agents too (they read XE_FORGE_AGENT)."""
    from xe_forge import agent_cli as agents

    if getattr(a, "engine", None) in agents.BACKENDS:
        os.environ["XE_FORGE_AGENT"] = a.engine


_RUN: list = []  # (args, run_dir) of the `run` in progress, for its OUTCOME.md


def main(argv: list[str]) -> int:
    """The CLI. A `run` writes run_dir/OUTCOME.md at every exit (outcome.py)."""
    is_run = bool(argv) and argv[0] == "run"
    if is_run:
        _RUN.clear()
    code = _main(argv)
    if is_run and _RUN:
        from xe_forge.frontend import outcome

        try:
            path = outcome.write(_RUN[1], _RUN[0], code)
        except Exception as exc:  # the record of a run must not change how it exits
            print(f"run: no OUTCOME.md ({type(exc).__name__}: {exc})", file=sys.stderr)
        else:
            if path:
                print(f"run: what was missing and what was ported -- {path}", flush=True)
    return code


def _main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        raise SystemExit(f"usage: xe-forge {{{','.join(COMMANDS)}}} ...")
    command, rest = argv[0], argv[1:]
    passthrough: list[str] = []
    if "--" in rest:
        i = rest.index("--")
        rest, passthrough = rest[:i], rest[i + 1 :]

    if command == "port-time":
        return port_time(rest)

    if command == "calibrate":
        from xe_forge.frontend import calibrate

        p = argparse.ArgumentParser(prog="xe-forge calibrate")
        p.add_argument("-o", "--output", type=Path, help="default: the per-device cache")
        p.add_argument("--read-bytes", type=int, default=1 << 30, help="> the card's caches")
        p.add_argument("--matmul-n", type=int, default=8192, help="square matmul size")
        p.add_argument("--iters", type=int, default=20)
        p.add_argument("--dtypes", nargs="*", help="matmul dtypes to measure (default: all)")
        a = p.parse_args(rest)
        _use_agent(a)
        return calibrate.main(a.output, a.read_bytes, a.matmul_n, a.iters, a.dtypes)

    if command == "abilities":
        # Before a capture, not inside one: a capture starts from a workload that must run,
        # and this starts from a model whose reference does more than the framework serves.
        # The listing tool is name-based and wrong in both directions (see the template), so
        # the step is an agent reading both trees, with the listing as its starting point.
        p = argparse.ArgumentParser(prog="xe-forge abilities", allow_abbrev=False)
        p.add_argument("-o", "--output", type=Path, required=True, help="where the answer goes")
        p.add_argument("--model", required=True, help="HF id or local path")
        p.add_argument("--framework", required=True, help="what serves it today")
        p.add_argument("--framework-python", required=True, help="the framework's interpreter")
        p.add_argument("--target", required=True, help="the framework's source tree to read")
        p.add_argument("--reference", help="the model's own implementation, already on disk")
        p.add_argument("--reference-repo", help="clone it instead, read-only, under --repos")
        p.add_argument("--repos", type=Path, default=Path("repos"), help="where clones live")
        p.add_argument("--filter", default="", help="the model family, when a tree holds many")
        # Default: sweep, then check what was swept, then join. Two sessions rather than one
        # doing both work items, which cost 4.5x the wall clock for the same reading because
        # the first answer rode in context on every later call. Each half is also a flag of
        # its own, for re-running one without the other.
        p.add_argument(
            "--sweep-only", action="store_true",
            help="find and rank the abilities, and skip the check of them",
        )  # fmt: skip
        p.add_argument(
            "--verify", metavar="ABILITIES_JSON",
            help="check the rows of an answer already written, and nothing else: no sweep, "
            "no ranking",
        )  # fmt: skip
        p.add_argument("--max-turns", type=int, default=120)
        p.add_argument(
            "--engine", default=os.environ.get("XE_FORGE_AGENT") or "claude",
            choices=("claude", "codex", "dspy-agent"),
            help="the agent CLI (default: $XE_FORGE_AGENT, else claude)",
        )  # fmt: skip
        a = p.parse_args(rest)
        _use_agent(a)
        # No reference is a narrower question, not a missing argument: the fallback alone says
        # which modes this deployment can already run that the target cannot be asked for.
        if not a.reference and not a.reference_repo:
            print("abilities: no reference given -- the fallback is the only source of rows "
                  "and the only thing that could judge a port of one", flush=True)  # fmt: skip
        if a.sweep_only and a.verify:
            raise SystemExit("xe-forge abilities: --sweep-only and --verify do opposite halves")
        if a.verify and not Path(a.verify).is_file():
            raise SystemExit(f"xe-forge abilities: no {a.verify}")
        a.mode = "sweep" if a.sweep_only else "verify" if a.verify else "both"
        from xe_forge.frontend.abilities import digest, merge

        common = {"model": a.model, "framework": a.framework, "target": a.target,
                  "reference": a.reference or str(a.repos), "reference_repo": a.reference_repo,
                  "repos": a.repos, "filter": a.filter, "python": a.framework_python}  # fmt: skip

        def session(mode: str, out: Path, answer_to_check: Path | None):
            """One agent session. ``answer_to_check`` reaches it as a digest, never whole."""
            digested = None
            if answer_to_check is not None:
                out.mkdir(parents=True, exist_ok=True)
                digested = out / "previous-digest.json"
                digested.write_text(
                    json.dumps(digest(json.loads(answer_to_check.read_text())), indent=1) + "\n"
                )
                print(f"abilities: {answer_to_check} -> {digested} "
                      f"({answer_to_check.stat().st_size} -> "
                      f"{digested.stat().st_size} B)")  # fmt: skip
            ctx = {**common, "mode": mode,
                   "previous": str(digested.resolve()) if digested else None}  # fmt: skip
            return _agent("abilities", "frontend-abilities.md.j2", ctx, out, "abilities.json",
                          a.framework_python, a.max_turns)  # fmt: skip

        from xe_forge.skills.abilities import roots as name_roots

        where = name_roots(_sweep_roots(a.output, a.reference, a.repos, a.target),
                           a.framework_python)  # fmt: skip

        def names_hold(answer: dict) -> bool:
            # The names are what a run is told to name (--mode, a Slurm test): one that is not
            # the entry point in code would differ on the next sweep, so the sweep fails here.
            from xe_forge.frontend.abilities import name_problems

            bad = name_problems(answer, where)
            for line in bad:
                print(f"abilities: BAD NAME {line}", file=sys.stderr)
            return not bad

        if a.mode == "both":
            # Sweep, then check what was just swept. Sequential because the second session
            # needs the first one's answer -- but each carries one work item, which is what
            # made one combined session slow, not the amount of reading.
            swept = session("sweep", a.output / "sweep", None)
            if swept is None or not names_hold(swept):
                return 1
            checked = session("verify", a.output / "verify", a.output / "sweep/abilities.json")
            if checked is None:
                return 1
            got = merge(swept, checked)
            a.output.joinpath("abilities.json").write_text(json.dumps(got, indent=1) + "\n")
            rows = checked.get("checked") or []
            print(f"abilities: joined {len(got.get('abilities') or [])} swept rows with "
                  f"{len(rows)} checked -- "
                  f"{sum(1 for r in rows if r.get('verdict') == 'corrected')} corrected, "
                  f"{sum(1 for r in rows if r.get('cited_ok') is False)} citing lines that do "
                  f"not say it; {a.output / 'abilities.json'}")  # fmt: skip
        else:
            got = session(a.mode, a.output, Path(a.verify) if a.verify else None)
            if got is None or (a.mode == "sweep" and not names_hold(got)):
                return 1
        if a.mode == "verify":
            rows = got.get("checked") or []
            for row in rows:
                if row.get("verdict") != "confirmed":
                    print(f"abilities: {row.get('verdict', '?').upper()} {row.get('name')}: "
                          f"was {row.get('was')}; is {row.get('is')}")  # fmt: skip
            bad = [r for r in rows if r.get("cited_ok") is False]
            print(f"abilities: {len(rows)} rows checked, "
                  f"{sum(1 for r in rows if r.get('verdict') == 'confirmed')} confirmed, "
                  f"{len(bad)} citing lines that do not say it")  # fmt: skip
            return 0
        absent = [x for x in got.get("abilities") or [] if x.get("state") != "served"]
        # Ranked, and grouped by kind: a mode and a guidance knob are not the same size of
        # thing, and a flat list of twenty invites comparing them as if they were.
        for item in sorted(absent, key=lambda x: (x.get("rank") or 1 << 16, x.get("name", ""))):
            mark = {"corrected": " CORRECTED", "unsettled": " UNSETTLED"}.get(item.get("checked"))
            print(f"abilities: {item.get('rank')} {item.get('kind'):13s} {item.get('state'):8s}"
                  f" {item.get('name')} ({item.get('needs_weights') or 'no extra weights'})"
                  f" {item.get('reference')}"
                  f"{mark or ''}"
                  f"{' CITATIONS' if item.get('citations_suspect') else ''}")  # fmt: skip
        for key in ("corrections", "added", "unsettled"):
            for line in got.get(key) or []:
                label = "UNSETTLED" if key == "unsettled" else key.upper()[:-1]
                print(f"abilities: {label} {line}")
        for route, found in (got.get("routes") or {}).items():
            print(f"abilities: route {route} -- {found}")
        print(f"abilities: {len(absent)} not served; next {got.get('pick')} -- "
              f"{got.get('why', '')}")  # fmt: skip
        # An answer with nothing to add is a result, not a failure: the framework is current.
        return 0

    if command == "optimize":
        from xe_forge.frontend import collect, manifest

        p = argparse.ArgumentParser(prog="xe-forge optimize")
        p.add_argument("manifest", type=Path)
        _add_optimize_args(p)
        a = p.parse_args(rest)
        _use_agent(a)
        a.passthrough = passthrough
        run_dir = a.manifest.resolve().parent
        pairs = optimize(a.manifest.resolve(), run_dir, a)
        summary = collect.collect(run_dir, manifest.load(a.manifest), pairs)
        print(summary.read_text())
        return 0

    # run: capture (agent) -> name (agent) -> analyze -> optimize -> collect [-> fuse] [-> prove]
    from xe_forge.frontend import collect, manifest

    p = argparse.ArgumentParser(prog="xe-forge run", allow_abbrev=False)
    p.add_argument("-o", "--output", type=Path, required=True, help="run directory")
    p.add_argument("--framework", required=True, help="what runs the model (vllm, openvino, ...)")
    p.add_argument("--model", required=True, help="HF id or local path")
    p.add_argument("--framework-python", required=True, help="the framework's interpreter")
    p.add_argument(
        "--framework-note", action="append", default=[], metavar="TEXT",
        help="a constraint the capture agent cannot discover: a setting this framework "
        "needs on this machine, and why. Repeatable. The code never reads it -- it is "
        "handed to the agent verbatim. Example: LTX on XPU needs "
        "--stage-overrides '{\"0\":{\"extras\":{\"ltx2_use_conv_vae\":true}}}' because the "
        "default VAE decoder loads a NATTEN kernel that has no XPU build, and the failure "
        "lands after the whole denoise is paid for",
    )  # fmt: skip
    p.add_argument(
        "--reference-python",
        help="GPU torch + transformers, for a patch's reference tokens (default: the framework's)",
    )
    p.add_argument(
        "--mode",
        dest="ability",
        help="the mode of the model to run, by its name in the ability sweep, exactly: the "
        "entry point in code, <module>:<Symbol>[arg=value] (e.g. "
        "wan.speech2video:WanS2V.generate), so it can be named before any sweep. A mode the framework does not serve is ported first, then "
        "captured; a served one is captured as it is. Without it, a run that sweeps lists "
        "the modes its input and output kinds fit (run_dir/modes.txt) and stops: the run "
        "never chooses one itself",
    )
    p.add_argument(
        "--reference",
        help="the model's own implementation on disk, for a port to be judged against when "
        "the framework's fallback does not serve the mode. With --target it also turns the "
        "ability sweep on: a vision run then establishes which modes the framework serves "
        "before measuring one, because a capture of the wrong mode succeeds silently",
    )
    p.add_argument(
        "--target",
        help="the framework's own source tree, for the ability sweep to read",
    )
    p.add_argument(
        "--reference-repo",
        help="clone the model's own implementation instead of pointing at one on disk",
    )
    p.add_argument(
        "--abilities", type=Path,
        help="the abilities.json --mode names a row of; its findings (the reference lines, "
        "the inputs, the seams) are handed to the port instead of being re-derived",
    )  # fmt: skip
    _add_workload_args(p)
    # unset, so --rows can refuse them; the defaults are set once parsed
    p.set_defaults(batch=None, input_len=None, output_len=None)
    p.add_argument("--rows", type=Path, help="rows.yaml: several (batch, input_len, output_len, "
                   "weight) served by one run, in place of --batch/--input-len/--output-len "
                   "(frontend/rows.py)")  # fmt: skip
    p.add_argument(
        "--prompt-file",
        help="text the prompts are sliced from, batch x input-len tokens at least (default: "
        "fixed synthetic token ids)",
    )
    p.add_argument(
        "--precision",
        default="auto",
        help="compute dtype: auto (the framework's default) or a torch name / bf16 ...",
    )
    p.add_argument("--kv-cache", default="auto",
                   help="KV cache dtype: auto (the framework's default) or a torch name, e.g. float8_e4m3fn")  # fmt: skip
    _add_analyze_args(p)
    p.add_argument(
        "--name-coverage", type=float, default=0.99,
        help="share of device time whose ops the naming agent places",
    )  # fmt: skip
    p.add_argument("--analyze-only", action="store_true", help="stop after the manifest")
    p.add_argument(
        "--agent-max-turns", type=int,
        help="turn limit of the capture, name and prove agents (default: --max-turns)",
    )  # fmt: skip
    p.add_argument(
        "--prove", action="store_true", help="build the stack with the winning patches and "
        "measure them in the model (prove.py)"
    )  # fmt: skip
    p.add_argument("--prove-repeat", type=int, default=3, help="captures per arm")
    p.add_argument(
        "--fuse", action="store_true", help="after optimizing, fuse chains of ops into one "
        "kernel on the patched repositories (serving-only, as a rule; frontend/fuse.py)"
    )  # fmt: skip
    p.add_argument("--fuse-top", type=int, default=2, help="fusions to optimize")
    p.add_argument(
        "--stack-check", action="store_true", help="each port-back agent builds and tests "
        "its port in the framework's stack (Xe-Forge --stack-python)"
    )  # fmt: skip
    _add_optimize_args(p)
    a = p.parse_args(rest)
    # --input is sugar over the typed lists, folded in before anything reads them: the
    # workload, the ability choice and the capture prompt all want the kinds, not the flag.
    sort_inputs(a)
    from xe_forge.frontend.dtypes import canonical, parse_quantization

    try:
        a.precision = a.precision if a.precision == "auto" else canonical(a.precision)
        a.kv_cache = a.kv_cache if a.kv_cache == "auto" else canonical(a.kv_cache)
        parse_quantization(a.quantization)
        from xe_forge.frontend import rows

        given = {k: getattr(a, k) for k in rows.KEYS}
        if a.workload == "text" and (a.prompt is not None or a.negative_prompt is not None):
            raise ValueError("--prompt is for --workload vision; a text run's prompts are "
                             "--prompt-file")  # fmt: skip
        if a.workload != "text":
            text_only = {"--rows": a.rows, "--prompt-file": a.prompt_file,
                         "--kv-cache": a.kv_cache != "auto"}  # fmt: skip
            # Not `given`: that name holds the row keys read above, and rebinding it here
            # left it an empty list on every vision run -- so `given.items()` below raised
            # AttributeError before the run started.
            if text_given := [f for f, v in text_only.items() if v]:
                raise ValueError(f"{', '.join(text_given)}: for --workload text only")
            a.prompt = VISION_PROMPT if a.prompt is None else a.prompt
        if a.rows and any(v is not None for v in given.values()):
            raise ValueError("--rows replaces --batch, --input-len and --output-len")
        # the anchor row (the largest) is the one the capture agent captures
        a.rows = rows.load(a.rows) if a.rows else []
        first = a.rows[0] if a.rows else {"batch": 1, "input_len": 512, "output_len": 32}
        for k, v in given.items():
            setattr(a, k, first[k] if v is None else v)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    _use_agent(a)
    a.passthrough = passthrough
    turns = a.agent_max_turns or a.max_turns
    run_dir = a.output.resolve()
    _RUN[:] = [a, run_dir]
    repos = Path(a.kernel_repos).resolve() if a.kernel_repos else REPO_DIR.parent
    # Before an agent is started and a model is loaded: a missing input image would
    # otherwise surface as a launcher failure minutes in, blamed on the framework.
    missing = [x for f in INPUT_FIELDS.values() for x in (getattr(a, f, None) or [])
               if not Path(x).is_file()]  # fmt: skip
    if missing:
        print(f"run: no such input file: {', '.join(missing)}", file=sys.stderr)
        return 1
    stack = run_dir / "stack.json"  # a patched framework, when one was needed
    python = json.loads(stack.read_text())["python"] if stack.is_file() else a.framework_python
    # The run's inputs (runtime.inputs): a copy in the run dir, so every agent and gate reads
    # one stable path, tied by its sha256. Room for other kinds (images, observations).
    a.inputs = {}
    if a.prompt_file:
        from xe_forge.skills.capture import _sha256

        prompts = run_dir / "inputs" / "prompts.txt"
        prompts.parent.mkdir(parents=True, exist_ok=True)
        if not prompts.is_file() or prompts.read_bytes() != Path(a.prompt_file).read_bytes():
            shutil.copyfile(a.prompt_file, prompts)
        a.inputs = {"prompts": {"file": str(prompts), "sha256": _sha256(prompts)}}
    code = swept_abilities(a, run_dir, turns)
    if code:
        return code
    if (getattr(a, "ability", None) or getattr(a, "abilities", None)) and not (
        run_dir / "capture.json"
    ).is_file():
        # Before the capture, not inside it: see port().
        code, python = port(a, python, run_dir, turns, repos)
        if code != 0:
            print("run: stopped before the capture (the port did not hold)", file=sys.stderr)
            return code
    if a.workload == "vision" and a.steps is None:
        # No port set it: the mode the framework serves, whose default nobody read. A run dir
        # ported before keeps the count it was ported for.
        print(f"run: {resolve_steps(a, _json_or_empty(run_dir / 'port' / 'steps.json'))}",
              flush=True)  # fmt: skip
    capture_path = run_dir / "capture.json"
    if not capture_path.is_file():
        code, python = capture(a, python, run_dir, turns, repos)
        if code != 0:
            why = f"killed by signal {-code}" if code < 0 else f"exit {code}"
            print(f"run: stopped before analysis ({why})", file=sys.stderr)
            return code if code > 0 else 1
    from xe_forge.frontend import ir

    cap = ir.load(capture_path)  # once; the parse with names below rewrites it for analyze
    rt = cap.run.get("runtime") or {}
    want = {"framework": a.framework, **workload(a), "prompts": a.inputs.get("prompts")}
    # The run's one input is its prompt file; other files the launcher records (a tokenizer)
    # are its own, checked by the parse, not part of which run this is.
    have = {"framework": cap.run.get("framework"), **{k: rt.get(k) for k in workload(a)},
            "prompts": (rt.get("inputs") or {}).get("prompts")}  # fmt: skip
    for k in (
        "precision",
        "quantization",
        "kv_cache",
    ):  # declared ones the launcher writes verbatim
        if getattr(a, k) != "auto":
            want[k], have[k] = getattr(a, k), str(rt.get(k))
    if "quantization" in want and have["quantization"].rpartition(":")[0] == want["quantization"]:
        have["quantization"] = want[
            "quantization"
        ]  # a declared scheme, the stored dtype added to it
    model_was = (cap.run.get("model") or {}).get("name")
    if not _same_workload(want, have) or not _same_model(a.model, model_was):
        print(f"run: {capture_path} is a capture of {have} of {model_was!r}, not {want} of "
              f"{a.model!r}; remove it to capture again", file=sys.stderr)  # fmt: skip
        return 1
    code, python = name_and_read(a, cap, run_dir, python, turns, repos)
    if code != 0:
        return code
    if len(a.rows) > 1:  # analyze and every step after it read the merged capture
        merged, problem = capture_rows(a, run_dir, python)
        if problem:  # a launcher that ignores the rows' sizes goes back once to its agent
            print(f"run: {problem}; back to the capture agent", file=sys.stderr)
            if (run_dir / "session.log").is_file():
                (run_dir / "session.log").replace(run_dir / "session-rows.log")
            code, python = capture(a, python, run_dir, turns, repos, refused=[problem])
            if code == 0:
                code, python = name_and_read(a, ir.load(capture_path), run_dir, python, turns,
                                             repos)  # fmt: skip
            if code != 0:
                return code if code > 0 else 1
            merged, problem = capture_rows(a, run_dir, python)
        if merged is None:
            print(f"run: the rows were not captured{f' ({problem})' if problem else ''}",
                  file=sys.stderr)  # fmt: skip
            return 1
        capture_path = merged
        if a.prove:
            print("run: --prove measures the anchor row only", file=sys.stderr)
    _collect_outputs(run_dir)
    path = analyze(capture_path, run_dir, a)
    path = analyze(capture_path, run_dir, a, inputs(path, run_dir, a, python, turns, repos))
    if a.workload != "text" and not a.analyze_only:
        # Optimizing is allowed here, and nothing is merged by it. A trial is kept only if
        # it is faster AND torch.allclose against the baseline kernel at the spec's
        # tolerance -- a comparison of two tensors, which knows nothing about images. What
        # a vision workload has no answer for is the step after: proving the whole model
        # still produces an acceptable image. A kernel can pass its tolerance and still
        # shift the picture, because the difference compounds over the denoising steps.
        # So a patch is written and left for a person to judge; `mergeable` stays no
        # without a stack check, which is what collect already does.
        print(f"run: {a.workload} workload -- a missing-op patch is checked against the "
              "framework's own torch path (patch-*/quality.json, with the op gain), but an "
              "optimized kernel is not: it is kept on a per-kernel tolerance, and --prove "
              "compares time only. A kernel can pass its tolerance and still shift the "
              "picture over the denoising steps, so look at the images before using any "
              "patch from this run.")  # fmt: skip
    if a.analyze_only:
        return 0
    a.stack_python = python if a.stack_check else None
    pairs = optimize(path, run_dir, a)
    summary = collect.collect(run_dir, manifest.load(path), pairs)
    if a.fuse:
        fused = fuse(capture_path, run_dir, a, python, turns, repos)
        if fused is not None:
            table = fused.read_text().split("\n", 2)[2]  # without its "# Results" title
            summary.write_text(summary.read_text() + "\n## Fusions\n\n" + table)
    if a.prove:
        from xe_forge.frontend import prove

        section = prove.prove(run_dir, recapture, python, a.prove_repeat, turns)
        summary.write_text(summary.read_text() + "\n" + section)
    print(summary.read_text())
    return 0
