"""The framework frontend's commands: run, optimize (an existing kernels.yaml again), calibrate.

Anything after ``--`` is passed unchanged to every X-Forge run ``optimize`` starts.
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

import x_forge
from x_forge.frontend import CACHE
from x_forge.frontend.abilities import KINDS

COMMANDS = ("optimize", "run", "calibrate", "abilities", "port-time")
SRC_DIR = Path(x_forge.__file__).resolve().parents[1]
REPO_DIR = SRC_DIR.parent


# ── capture ────────────────────────────────────────────────────────────────


def _tool(python: str, *argv: str, problems: list | None = None, **env: str) -> int:
    """An ``x-forge-skill`` tool under ``python``, with this package on its path; the PROBLEM
    lines it prints are added to ``problems`` when given."""
    full = dict(os.environ, **env)
    full["PYTHONPATH"] = os.pathsep.join(p for p in (str(SRC_DIR), full.get("PYTHONPATH")) if p)
    cmd = [python, "-m", "x_forge.skills", *argv]
    print(f"run: {shlex.join(cmd)}", flush=True)
    if problems is None:
        return subprocess.call(cmd, env=full)
    proc = subprocess.run(cmd, env=full, stdout=subprocess.PIPE, text=True)
    print(proc.stdout, end="", flush=True)
    for ln in proc.stdout.splitlines():  # a tool's PROBLEM lines, a check's FAIL lines
        problems += [ln.split(m, 1)[1] for m in (": PROBLEM ", ": FAIL ") if m in ln][:1]
    return proc.returncode


def _shapes(ops, top: int | None = 12) -> list[dict]:
    """The op's distinct shapes, most device time first: identical ones merged, so a shape
    that runs rarely (prefill next to many decode steps) is never crowded out."""
    from x_forge.frontend.canonical import _named_dims as named_dims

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
    from x_forge.frontend import agent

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
    # A robot policy (vision-language-action): what it sees, what it is told, the robot's
    # state, and the actions it returns -- denoised over `steps` when it denoises them.
    "action": ("batch", "steps", "calls", "input_images", "state", "prompt"),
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
        return f"steps: {DEFAULT_STEPS}, X-Forge's default -- nothing said what this mode runs"
    if own and a.steps != own:
        return (
            f"steps: {a.steps} as asked -- WARNING: the mode's own default is {own}{where}; "
            "a profile of a step count nobody runs ranks the kernels for the wrong work"
        )
    return None


# The prompt a vision run, or the instruction an action run, uses when none is given: one
# fixed text, so captures of the same model on two frameworks, or two days, run the same work.
VISION_PROMPT = "A red fox standing in fresh snow at the edge of a pine forest, morning light"
ACTION_PROMPT = "Pick up the red cube and put it in the bowl"


def _add_workload_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--workload", default="text", choices=sorted(WORKLOADS),
                   help="what one measured run is: a text decoder's prefill and decode "
                   "steps, a vision model's denoising steps at a resolution, or a robot "
                   "policy's calls on what it sees")  # fmt: skip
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
                   help="denoising steps [vision; action: the policy's own when not given, "
                   "recorded as it ran]. Vision unset: the mode's own default as the abilities "
                   f"sweep read it, else {DEFAULT_STEPS}. Set: used as given, with a warning when "
                   "the mode's own default differs")  # fmt: skip
    p.add_argument("--height", type=int, default=1024, help="image height [vision]")
    p.add_argument("--width", type=int, default=1024, help="image width [vision]")
    p.add_argument("--input-image", action="append", default=[], metavar="PATH",
                   help="an image the model takes as input [vision, action]: the one being "
                   "edited, the first frame of a video, or a camera view a policy sees -- "
                   "required for action. Repeatable -- some editing models take "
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
                   "may round this up to what its latent layout allows, so record what actually ran")  # fmt: skip
    p.add_argument("--prompt", help=f"the text prompt [vision], default {VISION_PROMPT!r}; "
                   f"the instruction [action], default {ACTION_PROMPT!r}. Part of what a "
                   "capture is, as the input images are")  # fmt: skip
    p.add_argument("--negative-prompt", help="the negative prompt [vision], for a pipeline "
                   "that takes one")  # fmt: skip
    # action
    p.add_argument("--calls", type=int, default=8,
                   help="policy calls in one measured run, one per control step [action]")  # fmt: skip
    p.add_argument("--state", metavar="PATH",
                   help="the robot state the policy is given [action], a .npy or .json; "
                   "zeros of the policy's state size when not given")  # fmt: skip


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
                f"x-forge: --input {path}: this machine's mime database does not call it an "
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
        elif k == "state" and v:
            v = str(Path(v).resolve())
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

    A launcher is right to record more than a path (size, mode, a note), which is what a
    reader wants. The path is what identifies the input; the rest is description, so it is
    not compared.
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
        elif key == "state":
            if _image_paths(want[key]) != _image_paths(have.get(key)):
                return False
        elif key in ("prompt", "negative_prompt"):
            # No prompt is written two ways and means one thing. The CLI leaves the field
            # None when it was not given; a launcher records the empty string it really
            # passed, because the pipeline wants a string. None and '' are the same prompt.
            if (want[key] or None) != (have.get(key) or None):
                return False
        elif want[key] != have.get(key):
            return False
    return True


def _wanted(a) -> dict:
    """What identifies the run ``a`` asks for, as JSON reads it back."""
    want = {"framework": a.framework, "model": a.model, **workload(a),
            "prompts": a.inputs.get("prompts")}  # fmt: skip
    want |= {
        k: getattr(a, k)
        for k in ("precision", "quantization", "kv_cache")
        if getattr(a, k) != "auto"
    }  # declared ones, written verbatim
    if want.get("steps", 0) is None:  # left to the policy: whatever it ran is this run
        del want["steps"]
    return json.loads(json.dumps(want))


def _not_this_run(a, cap) -> str | None:
    """Why ``cap`` is not a capture of the run ``a`` asks for; None when it is."""
    rt, want = cap.run.get("runtime") or {}, _wanted(a)
    model_was = (cap.run.get("model") or {}).get("name")
    # The run's one input is its prompt file; other files the launcher records (a tokenizer)
    # are its own, checked by the parse, not part of which run this is.
    have = {"framework": cap.run.get("framework"), **{k: rt.get(k) for k in workload(a)},
            "prompts": (rt.get("inputs") or {}).get("prompts")}  # fmt: skip
    have |= {k: str(rt.get(k)) for k in ("precision", "quantization", "kv_cache") if k in want}
    if "quantization" in want and have["quantization"].rpartition(":")[0] == want["quantization"]:
        have["quantization"] = want["quantization"]  # a declared scheme, the stored dtype added
    want.pop("model")
    if _same_workload(want, have) and _same_model(a.model, model_was):
        return None
    return (f"meta.json's runtime records {have} of {model_was!r}; this run is {want} of "
            f"{a.model!r} -- record what ran exactly as the capture was asked")  # fmt: skip


def _same_model(want: str, have: str | None) -> bool:
    """Whether two model names mean the same model.

    They often differ without disagreeing: pass a local snapshot directory and the capture
    agent records the canonical id it resolved to. Both reduce to the same model id.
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

    Only the places a model writes are searched. Walking the whole run directory would pull
    in documentation images from cloned kernel repositories, which is worse than collecting
    nothing.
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
            # A policy's actions are a few hundred bytes: small, and still the whole output.
            actions = src.name == "actions.npy"
            if not actions and src.suffix.lower() not in {".png", ".jpg", ".jpeg", ".mp4", ".wav"}:
                continue
            if not src.is_file() or (not actions and src.stat().st_size < 1024):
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


def _source(spec: str | None) -> tuple[str | None, str | None]:
    """``URL@REF`` -> (URL, REF). An scp-style ``git@host:org/repo`` has its @ before the
    host, so an @ is a ref only when what precedes it already looks like a repository."""
    if not spec:
        return None, None
    url, sep, ref = spec.rpartition("@")
    return (url, ref) if sep and "/" in url else (spec, None)


def _setup_environ(got: dict, venv: Path) -> tuple[dict, list[str]]:
    """(this process's environment with the build's additions, why they are refused).

    A build only adds: ``env`` sets variables this node leaves unset, ``prepend`` puts
    directories inside the venv before a path variable's own value.
    """
    full, problems = dict(os.environ), []
    for k, v in (got.get("env") or {}).items():
        if k in os.environ and os.environ[k] != str(v):
            problems.append(f"env {k} replaces this node's own value; extend a path with prepend")
        full[str(k)] = str(v)
    for k, dirs in (got.get("prepend") or {}).items():
        dirs = [str(d) for d in (dirs if isinstance(dirs, list) else [dirs])]
        problems += [f"prepend {k}: {d} is not inside {venv}" for d in dirs
                     if not d.startswith(str(venv) + os.sep)]  # fmt: skip
        full[str(k)] = os.pathsep.join([*dirs, *filter(None, [os.environ.get(k)])])
    return full, problems


# What setup's additions replaced (None: unset). They are the framework's: X-Forge's own
# sessions run without them, or its torch loads the framework's runtime libraries.
_NODE_ENV: dict[str, str | None] = {}


def setup(a, run_dir: Path, turns: int) -> str | None:
    """The framework's interpreter, from a venv the setup agent builds; None when there is none.

    Built once per framework and source: a venv whose record (``x-forge-setup.json``) asks for
    the same is reused, its additions to the environment applied again. What the agent built
    is not the verdict: torch must see the device under the venv's python, checked here.
    """
    import hashlib

    from x_forge.frontend import CACHE

    asked = {"framework": a.framework, "source": a.framework_source}
    key = hashlib.sha256(json.dumps(asked, sort_keys=True).encode()).hexdigest()[:12]
    venv = Path(a.framework_venv or CACHE / "frameworks" / f"{a.framework}-{key}")
    venv = venv.expanduser().absolute()
    record = venv / "x-forge-setup.json"
    got = json.loads(record.read_text()) if record.is_file() else None
    if got is not None and got.get("asked") != asked:
        print(f"setup: {venv} holds {got.get('asked')}, not {asked}; pass another "
              "--framework-venv", file=sys.stderr)  # fmt: skip
        return None
    redo = _setup_environ(got, venv)[1] if got else []
    if got is None or redo or not Path(got.get("python", "")).is_file():
        if redo:
            print(f"setup: {record} is refused ({'; '.join(redo)}); back to the agent", flush=True)
        source, ref = _source(a.framework_source)
        context = {"framework": a.framework, "model": a.model, "device": a.device,
                   "source": source, "ref": ref, "venv": str(venv), "redo": redo}  # fmt: skip
        got = _agent("setup", "frontend-setup.md.j2", context, run_dir / "setup", "setup.json",
                     sys.executable, turns)  # fmt: skip
        if got is None:
            return None
        python = str(got.get("python", ""))
        if not python.startswith(str(venv) + os.sep) or not Path(python).is_file():
            print(f"setup: the agent's python {python!r} is not in {venv}", file=sys.stderr)
            return None
        environ, problems = _setup_environ(got, venv)
        if problems:
            print(f"setup: {'; '.join(problems)}", file=sys.stderr)
            return None
        probe = "import sys, torch; d = getattr(torch, sys.argv[1], None); sys.exit(not (d and d.is_available()))"
        if subprocess.call([python, "-c", probe, a.device], env=environ) != 0:
            print(f"setup: torch under {python} does not see the {a.device}", file=sys.stderr)
            return None
        got = {**got, "asked": asked}
        record.write_text(json.dumps(got, indent=1) + "\n")
    # The build is part of which run this is: a capture made in another is not this one's.
    kept = run_dir / "setup" / "framework.json"
    was = json.loads(kept.read_text()) if kept.is_file() else None
    if was and (run_dir / "capture.json").is_file() and was.get("commit") != got.get("commit"):
        print(f"setup: {run_dir / 'capture.json'} was captured on {a.framework} "
              f"{was.get('commit')}, not {got.get('commit')}; remove it to capture again",
              file=sys.stderr)  # fmt: skip
        return None
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(json.dumps(got, indent=1) + "\n")
    for k, v in _setup_environ(got, venv)[0].items():
        if os.environ.get(k) != v:
            _NODE_ENV.setdefault(k, os.environ.get(k))
            os.environ[k] = v
    a.framework_note = [*a.framework_note, *(str(n) for n in got.get("notes") or [])]
    print(f"setup: {a.framework} {got.get('version')} ({got.get('source')}@{got.get('ref')}, "
          f"{str(got.get('commit'))[:12]}) in {venv}", flush=True)  # fmt: skip
    return got["python"]


def framework_kb(framework: str) -> tuple[Path | None, dict]:
    """(the framework's own knowledge base directory, its framework.yaml facts): what the
    agents are told to read first and the facts their instructions act on. None and {} for a
    framework with none, whose agents find their way from its own docs and code."""
    import yaml

    if not framework or not framework.replace("-", "_").replace(".", "_").isidentifier():
        return None, {}
    # KNOWLEDGE_DIR first (a relative one read from the checkout, where its .env is), then
    # the checkout's own knowledge base.
    given = Path(os.environ.get("KNOWLEDGE_DIR") or "")
    roots = [given if given.is_absolute() else SRC_DIR.parent / given] if str(given) != "." else []
    for root in [*roots, SRC_DIR.parent / "knowledge_base"]:
        kb = (root / "frameworks" / framework).resolve()
        if kb.is_dir():
            facts = kb / "framework.yaml"
            return kb, (yaml.safe_load(facts.read_text()) or {}) if facts.is_file() else {}
    return None, {}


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
    from x_forge.skills.capture import on_host

    dev = getattr(a, "device", None) or os.environ.get("X_FORGE_DEVICE") or ""
    context = {"model": a.model, "framework": a.framework, "cache": CACHE,
               "device": dev, "on_host": on_host(a), "in_model_trials": trials_in_model(a),
               "workload": a.workload, "runtime_keys": WORKLOADS[a.workload],
               "framework_notes": getattr(a, "framework_note", []) or [],
               **workload(a), "inputs": getattr(a, "inputs", None) or {},
               "precision": getattr(a, "precision", "auto"),
               "quantization": getattr(a, "quantization", "auto"),
               "kv_cache": getattr(a, "kv_cache", "auto"), "refused": refused or [],
               "ability": getattr(a, "ability", None),
               "ability_served": bool(getattr(a, "ability_served", False)),
               "steps_of": getattr(a, "steps_of", None)}  # fmt: skip
    kb, facts = framework_kb(a.framework)
    context.update(framework_kb=str(kb) if kb else None, framework_facts=facts)
    print(f"capture: {a.framework}'s knowledge base: {kb or 'none'}", flush=True)
    stack = run_dir / "stack.json"
    for _ in range(3):
        rounds = json.loads(stack.read_text())["patches"] if stack.is_file() else []
        # What the patches made, so the capture agent runs on them: their patch.json.
        context["patched"] = [json.loads((Path(r) / "patch.json").read_text())
                              for r in rounds if (Path(r) / "patch.json").is_file()]  # fmt: skip
        work = run_dir / f"patch-{len(rounds) + 1}"  # after the stack: a resume never overwrites
        # A resume into a patch that was asked on this stack and workload: the capture agent
        # is not asked again what it already answered.
        kept = (
            json.loads((work / "request.json").read_text())
            if (work / "request.json").is_file()
            else None
        )
        if kept and (kept.get("python"), kept.get("model"), kept.get("workload")) != (
            python,
            a.model,
            json.loads(json.dumps(workload(a))),
        ):
            kept = None
        got = kept or _agent("capture", "frontend-capture.md.j2", context, run_dir,
                             "captured.json", python, turns)  # fmt: skip
        if got is None:
            return 1, python
        if got.get("fits") is False:
            print(f"capture: does not fit -- {got.get('reason', '')}", file=sys.stderr)
            return 3, python
        # A format this device has no kernel for: the run stops -- unless the framework has no
        # upstream (its engine is the patch agent's own code), where it is one more thing to add.
        if got.get("unsupported") == "precision" and facts.get("upstream", True) is not False:
            print(f"capture: {a.framework} cannot run {got.get('what')} on this device -- "
                  f"{got.get('reason', '')}", file=sys.stderr)  # fmt: skip
            return 3, python
        if "unsupported" not in got:
            # What the agent reports is not the verdict: the tool checks raw/ again here.
            raw, out = str(run_dir / "raw"), str(run_dir / "capture.json")
            if a.workload == "action" and not (run_dir / "raw" / "actions.npy").is_file():
                print(f"capture: no {raw}/actions.npy -- nothing could tell whether a patch "
                      "changes what the robot is told to do", file=sys.stderr)  # fmt: skip
                return 1, python
            return _tool(python, "capture", "parse", raw, "-o", out), python
        print(f"capture: {a.framework} lacks {got['unsupported']} {got.get('what')} "
              f"({got.get('reason')}); a patch first", flush=True)  # fmt: skip
        _note_missing(work, got["unsupported"], got.get("what"), got.get("reason"))
        # "missing" carries the KIND, not just the name: the reference a patch is measured
        # against depends on it (frontend-patch.md.j2). Without it the template could only
        # state the missing-op rule -- "the framework's own plain-torch path instead of your
        # new op" -- and a patch that added a whole pipeline had no op to switch off, so the
        # agent compared its new pipeline against the same new pipeline with SDPA attention.
        # That is not a baseline, and it is what runs/sglang-{pixart-sigma,cogvideox-2b}
        # reported as an op gain (0.945 and 1.038).
        ctx = {**context, "missing": got["unsupported"], "what": got.get("what"),
               "reason": got.get("reason"), "where": [str(w) for w in got.get("where") or []],
               "repos": repos, "reference": getattr(a, "reference", None),
               "ability_fallback": None,
               "abilities": str(a.abilities) if getattr(a, "abilities", None)
               else None}  # fmt: skip
        # Finished before (patched.json exists only once the agent answered): checked again,
        # not redone. A patch is the agent's hours; its check is minutes.
        done = kept is not None and all(
            (work / f).is_file() for f in ("patched.json", "patch.json")
        )
        if done:  # its build tests stay what they were written for
            ctx["in_model_trials"] = kept.get("in_model_trials") is True
        if not done:
            work.mkdir(parents=True, exist_ok=True)
            request = {k: got.get(k) for k in ("unsupported", "what", "reason", "where")}
            # in_model_trials: what the patch's build tests were written for (low_bit_repos).
            (work / "request.json").write_text(json.dumps(
                {**request, "python": python, "model": a.model, "workload": workload(a),
                 "in_model_trials": context["in_model_trials"]}, indent=1) + "\n")  # fmt: skip
            if _agent("patch", "frontend-patch.md.j2", ctx, work, "patched.json", python,
                      turns) is None:  # fmt: skip
                return 1, python
        check = ["patch", "check", str(work), "--repos", str(repos), "--framework-python",
                 python, "--model", a.model, "--batch", str(a.batch),
                 "--missing", check_missing(got["unsupported"])]  # fmt: skip
        if a.workload == "text":
            check += ["--input-len", str(a.input_len)]
        # An image or a video has no token to teacher-force, but it still has a reference:
        # `patch check` runs generate.sh a second time with X_FORGE_NATIVE=1 -- the
        # framework's own plain-torch path for the same op -- and compares the two, stage by
        # stage, as well as timing both for the op gain. Pass --no-reference to skip it.
        if getattr(a, "reference_python", None):  # the framework's own has no GPU transformers
            check += ["--reference-python", a.reference_python]
        if "prompts" in context["inputs"]:
            check += ["--prompt-file", context["inputs"]["prompts"]["file"]]
        if str(context["precision"]).startswith(("float", "bfloat")):  # declared, not auto
            check += ["--precision", context["precision"]]
        if context["quantization"] not in (None, "", "auto"):  # scored and reported, not gated
            check += ["--quantization", context["quantization"]]
            if facts.get("quantized_gate"):  # unless the framework quantizes it itself
                check += ["--quantized-gate", str(facts["quantized_gate"])]
        if facts.get("trial_build"):  # its kernels' trials are built with the patch's script
            check += ["--require-build"]
        if facts.get("step_dump") and a.workload == "text":  # its steps against the reference's
            check += ["--steps"]
        # --prove scores the tokens again on its patched build, with these same arguments.
        (work / "check-args.json").write_text(json.dumps(check[3:]) + "\n")
        redo: list = []
        code = _tool(python, *check, problems=redo)  # the gate is the tool's, not the agent's word
        if code != 0 and done:
            print(f"capture: the patch kept in {work} fails its check; back to its agent",
                  file=sys.stderr)  # fmt: skip
            if _agent("patch", "frontend-patch.md.j2", {**ctx, "redo": redo}, work,
                      "patched.json", python, turns) is None:  # fmt: skip
                return 1, python
            code = _tool(python, *check)
        if code != 0:
            print(f"capture: the patch in {work} does not pass its check", file=sys.stderr)
            return 1, python
        python = json.loads((work / "patch.json").read_text())["python"]
        stack.write_text(json.dumps({"python": python, "patches": [*rounds, str(work)]},
                                    indent=1) + "\n")  # fmt: skip
    print("capture: still unsupported after 3 patches", file=sys.stderr)
    return 1, python


def port_time(argv: list[str]) -> int:
    """``x-forge port-time RUN_DIR``: time a port that was checked before timing existed.

    The port's check ran one short correctness pass. This makes its generate.sh honour
    X_FORGE_TIMED=1 (one agent session, only if it does not yet) and then times the arms the
    check used -- the port, the reference arm, the served mode -- plus any further build of the
    port (``--arm optimized=<python>``: the port with an optimized kernel under it). The
    result goes into port/check.json "timing" and OUTCOME.md, as a check run with timing would
    have written it.
    """
    from types import SimpleNamespace

    from x_forge.frontend import outcome
    from x_forge.skills import patch as patch_skill

    p = argparse.ArgumentParser(prog="x-forge port-time", allow_abbrev=False)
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
                   help="what generate.sh's X_FORGE_NATIVE=1 arm runs, for a port whose check "
                   "named none (checked before the strong check existed): that arm is timed as "
                   "the reference. Ignored when check.json names one")  # fmt: skip
    p.add_argument("--max-turns", type=int, default=60)
    p.add_argument("--engine", default=os.environ.get("X_FORGE_AGENT") or "claude",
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
    if arm and "X_FORGE_NATIVE" not in (work / "generate.sh").read_text():
        p.error(f"--reference-arm: {work / 'generate.sh'} has no X_FORGE_NATIVE=1 arm to time")
    base = check.get("baseline") or {}
    mode = base.get("mode") if base.get("ran") and not a.no_served_mode else None
    python = _json_or_empty(work / "patch.json").get("python") or a.framework_python
    if "X_FORGE_TIMED" not in (work / "generate.sh").read_text():
        run = _json_or_empty(run_dir / "capture.json").get("run") or {}
        ctx = {"work": str(work), "framework": run.get("framework") or "the framework",
               "model": (run.get("model") or {}).get("name") or "the model", "reference_arm": arm,
               "baseline_mode": mode, "arms": sorted(extra.items())}  # fmt: skip
        got = _agent("port-time", "frontend-port-time.md.j2", ctx, work, "timed.json", python,
                     a.max_turns)  # fmt: skip
        if (
            got is None
            or got.get("error")
            or "X_FORGE_TIMED" not in (work / "generate.sh").read_text()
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


def _port_rounds(a, python: str, work: Path, vctx: dict, check: list, problems: list,
                 turns: int, code: int) -> int:  # fmt: skip
    """After the port check: 0 when the port is accepted, else 1.

    The fixed limits cannot tell a gap the port's code made from one its arithmetic or the
    arms' setups made. A strong failure, or a warn, that no baseline excuses ("diagnosable"
    in check.json) goes to a third session that neither wrote nor judged the port. It starts
    from inspect/ (where the gap is and its shape) and measures the cause:
      pass      not the port (rounding, the arms' setups, run-to-run spread): accepted;
      unproven  no defect found, the outputs alike, the cause not measured: accepted but
                not validated, and said so;
      fail      a defect, or one not ruled out: the judge fixes it, the check runs again.
    A reference arm that did not run goes back to the judge directly: there is no distance
    to diagnose. At most ``--port-rounds`` rounds. An exact failure (an output missing, a
    setting ignored, the input not read) is not diagnosed.
    """
    from x_forge.frontend.abilities import diagnosis_problems

    rounds = max(0, int(getattr(a, "port_rounds", 2) or 0))
    diagnosed = 0
    for n in range(1, rounds + 2):
        rec = _json_or_empty(work / "check.json")
        if not rec.get("diagnosable") and not (code != 0 and rec.get("reference_failed")):
            if code != 0:
                print("port: the check failed on something exact, not on a distance: no "
                      "diagnosis", file=sys.stderr)  # fmt: skip
            return code
        if n > rounds:
            # --port-rounds 0: no diagnosis and no judge round. The check's own verdict
            # stands -- a warn it passed is accepted, a failure stays one.
            print("port: --port-rounds 0, so the check's verdict stands: "
                  + ("passed with a gap no diagnosis looked at" if code == 0 else "failed"),
                  file=sys.stderr if code else sys.stdout, flush=True)  # fmt: skip
            return code
        got, ddir = None, None
        if rec.get("diagnosable"):
            diagnosed += 1
            ddir = work / f"diagnose-{diagnosed}"
            ddir.mkdir(parents=True, exist_ok=True)
            ctx = {**vctx, "problems": problems or _check_gaps(rec), "port_dir": str(work),
                   "round": n, "answer": "diagnosis.json",
                   "inspect": (rec.get("official") or {}).get("inspect") or rec.get("inspect"),
                   "previous": str(work / f"diagnose-{diagnosed - 1}" / "diagnosis.json"),
                   "reference_arm": (rec.get("official") or {}).get("arm")}  # fmt: skip
            print(f"port: the check leaves a gap no baseline excuses; a diagnose session "
                  f"measures its cause (round {n} of {rounds}, {ddir})", flush=True)  # fmt: skip
            started = time.time()
            got = _agent("port-diagnose", "frontend-port-diagnose.md.j2", ctx, ddir,
                         "diagnosis.json", python, turns)  # fmt: skip
            refused = ["the diagnose session gave no answer"] if got is None else (
                diagnosis_problems(got, [ddir, work], _json_or_empty(
                    Path(ctx["inspect"]) / "summary.json") if ctx["inspect"] else {},
                    since=started))  # fmt: skip
            verdict = "fail" if refused else got["verdict"]
            (ddir / "verdict.json").write_text(json.dumps(
                {"verdict": verdict, "refused": refused, "check_problems": problems},
                indent=1) + "\n")  # fmt: skip
            print(f"port: diagnosis round {n}: {verdict}"
                  + (f" (refused: {'; '.join(refused)})" if refused else
                     f" -- cause {got.get('cause')}: {str(got.get('why'))[:300]}"),
                  flush=True)  # fmt: skip
            if verdict in ("pass", "unproven"):
                rec.update({"pass": True, "passed_by": f"diagnosis ({verdict})",
                            "validated": verdict == "pass", "check_problems": problems,
                            "diagnosis": str(ddir / "diagnosis.json")})  # fmt: skip
                _time_accepted(a, work, rec, python, vctx)
                (work / "check.json").write_text(json.dumps(rec, indent=1) + "\n")
                return 0
            redo = [str((got or {}).get("for_the_judge") or "the diagnosis found a defect"),
                    *refused]  # fmt: skip
        else:
            print(f"port: the reference arm did not run; back to the judge (round {n} of "
                  f"{rounds})", flush=True)  # fmt: skip
            redo = [
                f"the check could not run the reference arm you named: "
                f"{'; '.join(problems) or 'see check.json'}"
            ]
        if n == rounds:
            break
        # Back to the judge: it has the arms wired and fixes the port (or the arm) in commits.
        for name in ("session.log", "prompt.md"):
            if (work / name).is_file():
                (work / name).rename(work / f"{Path(name).stem}-validate-{n}{Path(name).suffix}")
        ctx = {**vctx, "redo": redo, "diagnosis": str(ddir / "diagnosis.json") if ddir else None}
        if _agent("port-validate", "frontend-port-validate.md.j2", ctx, work,
                  "validated.json", python, turns) is None:  # fmt: skip
            return 1
        problems = []
        code = _tool(python, *check, problems=problems)
        rec = _json_or_empty(work / "check.json")
        if code == 0 and not rec.get("diagnosable"):
            return 0
    print(f"port: not accepted after {rounds} round(s)", file=sys.stderr)
    return 1


def _time_accepted(a, work: Path, rec: dict, python: str, vctx: dict) -> None:
    """The speed of a port the diagnosis accepted, into ``rec["timing"]``.

    The check times a port only when it passes it, so a port that failed the check on a
    distance and was then accepted had no speed at all. Timed here the same way: the port,
    the reference arm and the served mode, at the mode's own step count."""
    if rec.get("timing") or getattr(a, "workload", None) != "vision" or not getattr(
            a, "steps", None):  # fmt: skip
        return
    from types import SimpleNamespace

    from x_forge.skills import patch as patch_skill

    args = SimpleNamespace(timed_steps=a.steps, timed_repeat=2,
                           reference_arm=(rec.get("official") or {}).get("arm"),
                           baseline_mode=list(vctx.get("baseline_modes") or []),
                           # The stack before the port, as the check ran the served mode on:
                           # --framework-python may be unset (a venv the run built) or older
                           # than the stack earlier patches of this run left.
                           framework_python=python)  # fmt: skip
    port_python = _json_or_empty(work / "patch.json").get("python") or python
    print(f"port: timing the accepted port at {a.steps} step(s)", flush=True)
    patch_skill._timing(args, work, port_python, rec)


def _check_gaps(rec: dict) -> list[str]:
    """The stages a passing check warned on: what a diagnosis of a warn is about."""
    stages = ((rec.get("official") or {}).get("quality") or {}).get("stages") or []
    return [
        f"{s['stage']} {s['verdict']} ({s.get('why')})"
        for s in stages
        if s.get("verdict") in ("warn", "fail", "inconclusive")
    ] or ["see check.json"]


def check_missing(kind) -> str:
    """The ``patch check --missing`` value for what the capture reported missing.

    The check accepts model, op and ability. A capture can report other kinds -- a number
    format on a framework with no upstream is patched too -- and those are judged like a
    missing op, as they were before the flag existed; passing them through verbatim makes
    the check refuse its own arguments on every round."""
    return kind if kind in ("model", "op", "ability") else "op"


def _note_missing(work: Path, kind, what, reason) -> None:
    """work/missing.json: what the framework lacked that this patch adds (outcome.py reads it)."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "missing.json").write_text(json.dumps(
        {"kind": kind, "what": what, "reason": reason}, indent=1) + "\n")  # fmt: skip


def _list_modes(run_dir: Path, answer: dict, fit: list[dict], given, wanted) -> str:
    """The modes a run can name, written to run_dir/modes.txt and returned as text."""
    from x_forge.frontend.abilities import describe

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


def swept_abilities(a, run_dir: Path, turns: int, framework_python: str | None = None) -> int:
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
    from x_forge.frontend.abilities import cache_path

    # The interpreter the run resolved: --framework-python, or the venv the run built.
    framework_python = framework_python or a.framework_python
    reference = getattr(a, "reference", None)
    reference_repo = getattr(a, "reference_repo", None)
    cached = cache_path(CACHE, a.model, a.framework, a.target, reference or "")
    if cached.is_file():
        from x_forge.frontend.abilities import name_problems
        from x_forge.skills.abilities import roots as name_roots

        roots = _sweep_roots(cached.parent / cached.stem, reference, Path("repos"), a.target)
        bad = name_problems(json.loads(cached.read_text()),
                            name_roots(roots, framework_python))  # fmt: skip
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
                 "--framework", a.framework, "--framework-python", framework_python,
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
    row of an ``x-forge abilities`` answer that a person picked, and hands the capture a
    patched stack the same way a patch round does (``stack.json``).
    """
    work = run_dir / "port"
    stack = run_dir / "stack.json"
    wrote = _json_or_empty(work / "patched.json")
    split_pending = wrote.get("phase") == "write" and not (work / "validated.json").is_file()
    recheck = False
    # A port folder holds one mode's port. Resumed with another --mode, the paths below would
    # hand the capture (or the judge) the earlier mode's patch under the new mode's name.
    earlier = _json_or_empty(work / "missing.json")
    if (
        getattr(a, "ability", None)
        and earlier.get("kind") == "mode"
        and earlier.get("what")
        and str(earlier["what"]) != str(a.ability).strip()
        and ((work / "patch.json").is_file() or (work / "patched.json").is_file())
    ):
        print(f"port: {work} holds the port of {earlier['what']!r}, not {a.ability!r}: use "
              "another run directory for another mode", file=sys.stderr)  # fmt: skip
        return 1, python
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

    from x_forge.frontend.abilities import baseline_candidates, describe, fits, output_kinds

    row, answer = {}, {}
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
    # The baseline: served modes the code picks from the sweep's rows by one rule, best first
    # (abilities.baseline_candidates), or the ones the person named (--baseline-mode). Not the
    # row's "extends": two sweeps named two, and only one could run on the card.
    baselines = list(getattr(a, "baseline_mode", None) or []) or baseline_candidates(answer, row)
    if baselines:
        work.mkdir(parents=True, exist_ok=True)
        (work / "baseline-modes.json").write_text(json.dumps(baselines, indent=1) + "\n")
        print(f"port: baseline modes, best first: {', '.join(baselines)}", flush=True)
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
    from x_forge.frontend.abilities import checked_outputs

    # What the run's check is told beyond the arms: the prompt, the precision and the
    # settings the user gave. The judge runs the same flags, or it passes a check that the
    # run's then fails on a setting it was never shown -- an exact failure no round fixes.
    settings: list[str] = []
    if "prompts" in context["inputs"]:
        settings += ["--prompt-file", context["inputs"]["prompts"]["file"]]
    if str(context["precision"]).startswith(("float", "bfloat")):
        settings += ["--precision", context["precision"]]
    if a.workload == "vision":
        for name in ("frames", "height", "width"):
            if getattr(a, name, None):
                settings += [f"--{name}", str(getattr(a, name))]
    vctx = {**context, "handoff": json.dumps(wrote.get("handoff") or {}, indent=1),
            "check_settings": shlex.join(settings),
            "outputs": checked_outputs(a),
            "baseline_mode": baselines[0] if baselines else None,
            "baseline_modes": baselines,
            "max_usd": getattr(a, "port_max_usd", None),
            "repo": patch.get("repo", "<see patch.json>"),
            "base": patch.get("base", "<see patch.json>")}  # fmt: skip
    if recheck:
        judged = _json_or_empty(work / "validated.json") or None
    else:
        print(f"port: patch written; a second session judges it ({work / 'validated.json'})",
              flush=True)  # fmt: skip
        judged = _agent("port-validate", "frontend-port-validate.md.j2", vctx, work,
                        "validated.json", python, turns)  # fmt: skip
        if judged is None and (_json_or_empty(work / "validated.json")).get("reference_arm"):
            # The judge gave up on the check, but it built and named a reference arm: the
            # code's own check still runs, so a gap goes to the diagnosis, not to a stop.
            judged = {k: v for k, v in _json_or_empty(work / "validated.json").items()
                      if k not in ("error", "next_step")}  # fmt: skip
            print("port: the judge's answer is an error; the check runs on the arm it named",
                  flush=True)  # fmt: skip
    if judged is None:
        return 1, python
    check = ["patch", "check", str(work), "--repos", str(repos), "--framework-python", python,
             "--model", a.model, "--batch", str(a.batch), "--input-len",
             str(getattr(a, "input_len", 0)), "--missing", "ability"]  # fmt: skip
    # Not --no-reference: an ability has no arm that could run it before, but it does have a
    # gate -- `patch check --missing ability` runs generate.sh with X_FORGE_CONDITION=0, the
    # same workload without the new input, and fails a patch whose output does not change.
    check += settings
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
        # The served modes the baseline is taken from, best first: the check runs the first
        # that runs on both arms. Chosen by the code's rule, not by an agent.
        for mode in baselines:
            check += ["--baseline-mode", mode]
    # The speed of the port against the arm that judged it, at the mode's own step count
    # (the check runs are 1 step and load-dominated). Report only, recorded in check.json.
    if a.workload == "vision" and getattr(a, "steps", None):
        check += ["--timed-steps", str(a.steps)]
    # The settings the user gave (in ``settings``, above) are checked on the port's own
    # output: a mode that takes the frame count but is not given it derives one, and the
    # capture refuses that hours later.
    problems: list = []
    code = _tool(python, *check, problems=problems)
    if _port_rounds(a, python, work, vctx, check, problems, turns, code) != 0:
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
    from x_forge.frontend import ir

    capture_path, names = run_dir / "capture.json", run_dir / "names.json"
    for attempt in (1, 2):
        low_bit = low_bit_repos(a, run_dir)  # in the loop: a capture again may patch again
        kept = json.loads(names.read_text()) if names.is_file() else None
        if kept is not None and (kept.get("capture") != _stamp(cap)
                                 or _named_low_bit(kept, low_bit) != low_bit):  # fmt: skip
            print(f"run: {names} was written for another capture or for other repositories' "
                  "trials checked in the engine; naming again", file=sys.stderr)  # fmt: skip
            names.unlink()
        if not names.is_file():
            trial_build = framework_kb(getattr(a, "framework", ""))[1].get("trial_build")
            if trial_build and trials_in_model(a) and not low_bit:
                print("run: no patch of this run was built with tests that allow low-bit "
                      "kernels int8 activations; their ops are held to fp32 accuracy",
                      file=sys.stderr)  # fmt: skip
            # A capture.json a previous names.json annotated would show the namer its own old
            # answers (an op's "gemm" as given) and it would leave them out: name a clean one.
            if any("named" in o.framework_meta for o in cap.ops):
                if _tool(python, "capture", "parse", str(run_dir / "raw"), "-o", str(capture_path)):
                    return 1, python
                cap = ir.load(capture_path)

            def measure_peaks(dtypes, cap=cap):
                a.calibration = calibrate_missing(a.calibration, cap, run_dir, dtypes)
                return a.calibration

            name(capture_path, run_dir, python, turns, repos, a.name_coverage, a.calibration,
                 cap=cap, measure_peaks=measure_peaks if a.calibration else None,
                 low_bit_repos=low_bit)  # fmt: skip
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
    from x_forge.frontend import ir, rows
    from x_forge.skills.capture import _sha256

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
            if _tool(sys.executable, "capture", "run", str(launcher), "-o", str(raw),
                     FRAMEWORK_PYTHON=python, **rows.env(row)):  # fmt: skip
                print(f"run: row {i} {row} did not capture", file=sys.stderr)
                return None, None
        if _tool(python, *parse):  # the interpreter the anchor was read under: its schemas
            print(f"run: row {i} {row}: its capture is refused", file=sys.stderr)
            return None, None
        caps.append(ir.load(path))
        if not rows.ran(caps[-1], row):
            got = {k: (caps[-1].run.get("runtime") or {}).get(k) for k in rows.KEYS}
            env = " ".join(f"{k}={v}" for k, v in rows.env(row).items())
            return None, (f"run with {env} set, the launcher recorded runtime {got}: it must "
                          "run at those sizes and record them")  # fmt: skip
    merged = rows.merge(caps, a.rows)
    return ir.dump(merged, run_dir / "rows" / "capture.json"), None


def recapture(run_dir: Path, out_dir: Path, python: str, row: dict | None = None) -> int:
    """Re-run the cached launcher under ``python``'s venv, then parse; no agent. The tools
    run here: the stack's interpreter need not import them. ``row``: at that row's batch and
    lengths (``rows.env``); a capture not run at them is a failure."""
    from x_forge.frontend import ir, rows
    from x_forge.frontend.prove import PARSE_REFUSED

    launcher = str(run_dir / "launcher" / "run.sh")
    code = _tool(sys.executable, "capture", "run", launcher, "-o", str(out_dir / "raw"),
                 FRAMEWORK_PYTHON=python, **(rows.env(row) if row else {}))  # fmt: skip
    if code:
        return code
    parse = ["capture", "parse", str(out_dir / "raw"), "-o", str(out_dir / "capture.json")]
    if _tool(sys.executable, *parse):
        return PARSE_REFUSED
    if row and not rows.ran(ir.load(out_dir / "capture.json"), row):
        print(f"prove: the launcher did not run at {row} ({out_dir})", file=sys.stderr)
        return 1
    return 0


def name(
    capture_path: Path,
    run_dir: Path,
    python,
    max_turns: int,
    repos: Path,
    coverage: float,
    calibration: Path | None = None,
    cap=None,
    measure_peaks=None,
    low_bit_repos: list[str] | tuple[str, ...] = (),
) -> Path | None:
    """Run the naming agent over the costliest ops; the written names.json, or None.
    ``measure_peaks(dtypes)``: measures the compute dtypes the answer's costs declare into the
    calibration and returns its path, so the costs are checked at their own peak.
    ``low_bit_repos``: the repositories whose low-bit ops' tolerance may allow int8
    activations (:func:`low_bit_repos`)."""
    from x_forge.frontend import ir, naming
    from x_forge.frontend.canonical import _named_dims as named_dims
    from x_forge.frontend.canonical import arg_label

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
            # On a host: the code perf saw each node run, CPU time per symbol, by node name.
            **({"host": top.framework_meta["host"]} if top.framework_meta.get("host") else {}),
            "dims": named_dims(top),
            "shapes": _shapes(ops),  # what the namer reads; its costs are checked on all
        }
    (work / "ops.json").write_text(json.dumps(listing, indent=1) + "\n")
    model = cap.run.get("model") or {}
    (work / "config.json").write_text(json.dumps(model.get("config") or {}, indent=1) + "\n")
    from x_forge.frontend import calibrate
    from x_forge.models import DSL

    calib = json.loads(calibration.read_text()) if calibration else None
    kb, facts = framework_kb(cap.run.get("framework") or "")
    context = {
        "model": model.get("name"),
        "framework": cap.run.get("framework"),
        "framework_kb": str(kb) if kb else None,
        "framework_facts": facts,
        "low_bit_repos": sorted(low_bit_repos),
        "coverage": f"{covered:.0%}",
        "repos": repos,
        "routes": naming.ROUTES,
        "rows": naming.ROWS,
        "dsls": [d.value for d in DSL],
        "calibration": calib and {**calib, "matmul_tflops": calibrate.peaks(calib)[1]},
        "bound_cmd": shlex.join(
            [
                "x-forge-skill",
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
    from x_forge.frontend.analyze import NOISE

    if measure_peaks and (declared := naming.cost_dtypes(answer)):
        calib = json.loads(measure_peaks(declared).read_text())
    every = {k: {"shapes": _shapes(by_key[k], top=None)} for k in listing}
    wrong = naming.refuted(answer, every, calib, NOISE)
    for k, sub, why in wrong:
        print(f"name: cost dropped for {k}{f' [{sub}]' if sub else ''}: {why}", file=sys.stderr)
    naming.drop_costs(answer, wrong)
    missing = [k for k in listing if k not in answer["ops"]]
    if missing:
        print(f"name: {len(missing)} ops left unnamed: {', '.join(missing[:5])}", file=sys.stderr)
    answer["capture"] = _stamp(cap)
    answer["low_bit_repos"] = sorted(low_bit_repos)
    path = run_dir / "names.json"
    path.write_text(json.dumps(answer, indent=1) + "\n")
    return path


def _named_low_bit(kept: dict, now: list[str]) -> list[str] | None:
    """The repositories a kept names.json judged low-bit ops wider for. Without the record
    it was written before any could be: ``now``, so it is kept. Recorded for the run as a
    whole, an op of any repository may be wider: none unless it says no, else unknown."""
    if "low_bit_repos" in kept:
        return sorted(kept["low_bit_repos"] or [])
    if "in_model_trials" in kept:
        return None if kept["in_model_trials"] else []
    return now


def _stamp(cap) -> dict:
    """The capture's model, framework and runtime, to tie a names.json to it."""
    run = cap.run
    return {
        "model": (run.get("model") or {}).get("name"),
        "framework": run.get("framework"),
        "runtime": {k: v for k, v in (run.get("runtime") or {}).items() if not isinstance(v, dict)},
    }


CALIBRATE_TIMEOUT = int(os.environ.get("X_FORGE_CALIBRATE_TIMEOUT", 1800))


def calibrate_missing(path: Path, cap, run_dir: Path, also=()) -> Path:
    """Measure into the calibration at ``path`` the matmul peaks the capture's bounds read
    (and ``also``'s) and it lacks, so naming, analyze and the tools they start bound each
    dtype at its own.
    The calibration file the run reads from here: ``path``, or a copy in ``run_dir`` when
    ``path`` cannot be written."""
    import tempfile

    from x_forge.frontend import calibrate
    from x_forge.frontend.analyze import peak_dtypes

    def measure(dtypes: list[str]) -> dict | None:
        # A child process: measured here, the device memory and context would stay held
        # through the launchers and benchmarks this run starts next.
        with tempfile.TemporaryDirectory(prefix="xf-calibrate-") as tmp:
            out = Path(tmp) / "calibration.json"
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join(
                p for p in (str(SRC_DIR), env.get("PYTHONPATH")) if p
            )
            cmd = [sys.executable, "-m", "x_forge.cli", "calibrate", "-o", str(out),
                   "--dtypes", *dtypes]  # fmt: skip
            print(f"run: {shlex.join(cmd)}", flush=True)
            try:
                subprocess.call(cmd, env=env, timeout=CALIBRATE_TIMEOUT)
                return json.loads(out.read_text())
            except (subprocess.TimeoutExpired, OSError, ValueError):
                return None  # did not finish: nothing of it is kept

    calib = json.loads(path.read_text())
    if note := calibrate.other_device(calib, cap.run):
        print(f"run: NOTE {note}", file=sys.stderr)
    wanted = peak_dtypes(cap) | {d for d in also if calibrate.measurable(d)}
    merged = calibrate.complete(calib, wanted, measure)
    if merged is calib:
        return path
    print(f"run: matmul TFLOP/s now {merged['matmul_tflops']}", flush=True)
    for target in (path, run_dir / "calibration.json"):
        try:
            _write_atomic(target, json.dumps(merged, indent=1) + "\n")
        except OSError as exc:
            print(f"run: cannot write {target} ({exc})", file=sys.stderr)
            continue
        print(f"run: -> {target}", flush=True)
        return target
    print(f"run: the steps after this one read {path}, without the peaks just measured",
          file=sys.stderr)  # fmt: skip
    return path


def _write_atomic(path: Path, text: str) -> None:
    """``text`` into ``path`` whole or not at all: a reader never sees half a file."""
    import tempfile

    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        if path.exists():
            os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    except OSError:
        Path(tmp).unlink(missing_ok=True)
        raise


# ── analyze ────────────────────────────────────────────────────────────────


def _add_analyze_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--top", type=int, default=3, help="kernels to optimize")
    p.add_argument("--min-gain", type=float, default=0.005, help="smallest share worth it")
    p.add_argument("--at-roofline", type=float, default=0.8,
                   help="efficiency of its bound at which a kernel is left alone")  # fmt: skip
    p.add_argument("--calibration", type=Path, help="x-forge calibrate output")


def analyze(capture_path: Path, out_dir: Path, a: argparse.Namespace, weights=None) -> Path:
    from x_forge.frontend import analyze as an
    from x_forge.frontend import ir, manifest

    cap = ir.load(capture_path)
    calib = json.loads(a.calibration.read_text()) if a.calibration else None
    from x_forge.frontend.calibrate import other_device

    if note := other_device(calib, cap.run):
        print(f"analyze: NOTE {note}", file=sys.stderr)
    result = an.analyze(cap, top=a.top, min_gain=a.min_gain, calibration=calib,
                        at_roofline=getattr(a, "at_roofline", an.AT_ROOFLINE))  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis.json").write_text(json.dumps(result.as_dict(), indent=1) + "\n")
    print(f"analyze: {an.roofline_line(result.roofline())}")
    path = manifest.emit(result, cap, capture_path, out_dir, weights)
    enabled = [e for e in result.entries if e.enabled]
    if cap.run.get("counters"):
        print(f"analyze: counters cover {result.options['counters_pct']}% of device time")
    for d in result.options["unpeaked"]:
        print(f"analyze: {d} has no measured matmul peak in the calibration, so its compute "
              "bound is unknown: its workloads are bounded by bandwidth alone and left to the "
              "agents, never stopped at roofline")  # fmt: skip
    print(
        f"analyze: {len(cap.workloads)} workloads -> {len(result.entries)} kernels, "
        f"{len(enabled)} enabled ({', '.join(e.name for e in enabled) or 'none'}) -> {path}"
    )
    return path


def inputs(manifest_path: Path, run_dir: Path, a, python, turns, repos) -> dict:
    """{kernel: {shape: weight}} for each enabled kernel whose trial shapes the inputs
    agent chose and ``inputs check`` passed; the others are not optimized."""
    from x_forge.frontend import manifest
    from x_forge.skills import inputs as tool

    m = manifest.load(manifest_path)
    kernels = [{**e, "key": manifest.key(e)} for e in m["kernels"]
               if e.get("enabled") and e.get("record")]  # fmt: skip
    if not kernels:
        return {}
    work = run_dir / "inputs"
    work.mkdir(parents=True, exist_ok=True)
    check = ["x-forge-skill", "inputs", "check", str(work / "inputs.json"), "--manifest",
             str(manifest_path)]  # fmt: skip
    ctx = {"model": a.model, "framework": a.framework, "repos": repos,
           "check_cmd": shlex.join(check), "kernels": kernels}  # fmt: skip
    answer = _agent("inputs", "frontend-inputs.md.j2", ctx, work, "inputs.json", python, turns)
    problems, _ = tool.check(answer if isinstance(answer, dict) else {}, m)  # the tool's verdict
    for kernel, bad in problems.items():
        print(f"inputs: {kernel} not optimized: {'; '.join(bad)}", file=sys.stderr)
    passed = [e["key"] for e in kernels if e["key"] not in problems]
    return tool.weights(answer, passed) if passed else {}


# ── optimize ───────────────────────────────────────────────────────────────


def trials_in_model(opts) -> bool:
    """Whether this run can build a kernel trial into its engine and check it there: on a
    host, under an agent CLI."""
    from x_forge import agent_cli as agents
    from x_forge.skills.capture import on_host

    return on_host(opts) and getattr(opts, "engine", None) in agents.BACKENDS


def _build_tests(run_dir: Path) -> dict[str, dict[str, bool]]:
    """{repository name: {patch directory: whether its build script's tests were written to
    allow low-bit kernels int8 activations (request.json, beside it)}}, over the stack's
    patches that carry a build script."""
    stack = run_dir / "stack.json"
    out: dict[str, dict[str, bool]] = {}
    for d in (json.loads(stack.read_text()).get("patches") or []) if stack.is_file() else []:
        meta, asked = (
            json.loads((Path(d) / f).read_text()) if (Path(d) / f).is_file() else {}
            for f in ("patch.json", "request.json")
        )
        if meta.get("build"):
            name = Path(str(meta.get("repo"))).name
            out.setdefault(name, {})[str(d)] = asked.get("in_model_trials") is True
    return out


def low_bit_repos(opts, run_dir: Path) -> list[str]:
    """The repositories (by directory name) whose kernels on low-bit weights may be held to
    their block-quantized int8 activations' error instead of fp32 accuracy: the run builds
    each trial of that repository into its engine and checks it there (trials_in_model,
    ``inmodel.provider``), with a build script whose tests were written to allow it. A
    repository the run builds no trial of has no such check, and a patch kept from a run
    that checked its trials another way, or from before the record, holds fp32 accuracy in
    its tests, where a trial that quantizes would fail at its build: their kernels stay at
    fp32 accuracy, whatever another repository's may do."""
    from x_forge.frontend import inmodel

    if not trials_in_model(opts):
        return []
    allowed = []
    for name, tests in _build_tests(run_dir).items():
        builds = inmodel.provider(run_dir, Path(name))
        if builds is not None and tests.get(str(builds["patch"])):
            allowed.append(name)
    return sorted(allowed)


def _judged(entry: dict, low_bit: bool) -> dict:
    """What a workspace's trials are judged at: the tolerances of its spec's shapes, and
    whether they may be a low-bit kernel's with int8 activations (:func:`low_bit_repos`)."""
    import yaml

    spec = Path(entry.get("spec") or "")
    shapes = (yaml.safe_load(spec.read_text()) or {}) if spec.is_file() else {}
    tolerance = {
        variant: [{"rtol": s.get("rtol"), "atol": s.get("atol")} for s in at]
        for variant, at in shapes.items()
        if isinstance(at, list) and at and all(isinstance(s, dict) for s in at)
    }
    return json.loads(json.dumps({"low_bit": low_bit, "tolerance": tolerance}))


def _judged_otherwise(was, now: dict, once_low_bit: bool) -> bool:
    """Whether a kept workspace's trials were accepted on another judgement than ``now``,
    where either allows a low-bit kernel int8 activations: such a trial is not a result of a
    run that holds its op to fp32 accuracy, nor is an fp32-accurate one what a run that
    allows them was asked for. ``was``: the workspace's record, None when it has none --
    then only a repository once built with tests that allow them (``once_low_bit``) can
    have had a trial accepted with them. Two judgements at fp32 accuracy are never told
    apart: a finished workspace is kept."""
    if not isinstance(was, dict):
        return once_low_bit
    return bool(was.get("low_bit") or now["low_bit"]) and was != now


def _set_aside(workspace: Path, result: Path) -> Path:
    """Move a workspace, its status and its log out of the run's way and drop the result
    collected from it: its trial tree would otherwise be read with the next session's."""
    from x_forge.frontend import manifest

    n = 1
    while (aside := workspace.with_name(f"{workspace.name}.judged-otherwise-{n}")).exists():
        n += 1
    workspace.rename(aside)
    for suffix in (".status.json", ".log"):
        if manifest.sidecar(workspace, suffix).is_file():
            manifest.sidecar(workspace, suffix).rename(manifest.sidecar(aside, suffix))
    shutil.rmtree(result, ignore_errors=True)
    return aside


def inmodel_flags(run_dir: Path, entry: dict, repo: Path, opts) -> list[str]:
    """The workspace's flags that build each trial into the run's engine and check and time
    its kernel there on its own (``x-forge-skill inmodel``): for a kernel of a repository the
    run built into its stack with a build script and a kernel_check module, on a host, under
    an agent CLI. None of them otherwise."""
    from x_forge.frontend import inmodel

    if not (trials_in_model(opts) and entry.get("record")):
        return []
    if inmodel.provider(run_dir.resolve(), repo) is None:
        return []
    tool = [sys.executable, "-m", "x_forge.skills", "inmodel", "--run-dir",
            str(run_dir.resolve()), "--repo", str(repo)]  # fmt: skip
    bench = [*tool, "--record", str(entry["record"]), "--spec", "{spec}", "--baseline",
             "{baseline}", "--trial", "{trial}", "--variant", "{variant}", "--workspace",
             "{workspace}"]  # fmt: skip
    prof = [*tool, "--profile", "--kernel", entry["name"], "--spec", str(Path(entry["spec"]).resolve()),
            "--record", str(Path(entry["record"]).resolve()), "--trial", "{trial}",
            "--workspace", "{workspace}"]  # fmt: skip
    flags = ["--external-benchmark", shlex.join(bench),
             "--external-validate", shlex.join([*tool, "--build-only", "--trial", "{trial}"]),
             "--external-profile", shlex.join(prof), "--repo-trials"]  # fmt: skip
    # The op as PyTorch, the engine's own reference for this kernel: the workspace's semantics.
    ref = repo / "reference" / f"{entry['name']}.py"
    if ref.is_file() and not entry.get("reference"):
        flags += ["--reference", str(ref)]
    return flags


def x_forge_command(entry: dict, variant: str, repo: Path, workspace: Path, opts,
                     inmodel: list[str] | None = None) -> list[str]:  # fmt: skip
    from x_forge.skills.capture import on_host

    cmd = [
        sys.executable, "-m", "x_forge.cli",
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
    ]  # fmt: skip
    if not on_host(opts):  # a host profiles with perf, as its workspace says
        cmd.append("--unitrace")  # device timing, ComputeBasic and EU stall; --no-unitrace wins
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
    return cmd + list(inmodel or []) + list(opts.passthrough)


def _refuse_without_counters(device: str | None, rest: list, unitrace: str) -> None:
    """Stop before the optimize sessions start when unitrace may not read this Intel GPU's
    counters: every trial's profile would fail. Another GPU's counters are not the Intel
    driver's setting."""
    if (device or "").split(":")[0] != "xpu" or "--no-unitrace" in rest:
        return
    from x_forge.core.profiler import counter_access_denied

    why = counter_access_denied(unitrace)
    if why:
        raise SystemExit(f"optimize: {why}; or pass -- --no-unitrace to run without counters")


def optimize(
    manifest_path: Path, run_dir: Path, opts, built: Path | None = None
) -> list[tuple[str, str]]:
    """One X-Forge run per enabled (kernel, variant), in sequence; returns the pairs.
    ``built``: the run whose stack built the repositories, when that is not ``run_dir``: a
    fusion's, made on that run's winning patches in copies of its repositories, so judged
    with any of them."""
    from x_forge.frontend import manifest
    from x_forge.skills.capture import on_host

    data = manifest.load(manifest_path)
    # Where run's agents cloned them, given none: this run's, or (a fusion's manifest, in
    # <run>/fuse) the run's it was made in.
    fresh = [d / "kernel-repos" for d in (built or run_dir, run_dir.parent)]
    fresh = next((d for d in fresh if d.is_dir()), REPO_DIR.parent)
    repos_dir = Path(opts.kernel_repos or fresh).resolve()
    ws_root = run_dir / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    from x_forge import agent_cli as agents

    cli = agents.BACKENDS.get(opts.engine)
    if cli and shutil.which(cli.binary) is None:
        raise SystemExit(f"optimize: --engine {opts.engine} needs the {cli.binary!r} CLI on PATH")
    rest = list(opts.passthrough)
    unitrace = rest[rest.index("--unitrace-bin") + 1] if "--unitrace-bin" in rest[:-1] else (
        os.environ.get("UNITRACE_BIN", "unitrace"))  # fmt: skip
    on_gpu = not on_host(opts)
    if on_gpu and "--no-unitrace" not in rest and shutil.which(unitrace) is None:
        raise SystemExit(f"optimize: profiling needs unitrace ({unitrace!r} not found); "
                         "set UNITRACE_BIN, or pass -- --no-unitrace")  # fmt: skip
    _refuse_without_counters(getattr(opts, "device", None), rest, unitrace)

    low_bit = set(low_bit_repos(opts, built or run_dir))
    once = {name for name, tests in _build_tests(built or run_dir).items() if any(tests.values())}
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
            repo = manifest.resolve_repo(entry["repo"], repos_dir)
            judged = _judged(entry, bool(low_bit) if built else repo.name in low_bit)
            suspect = bool(once) if built else repo.name in once
            if workspace.is_dir() and _judged_otherwise(done.get("judged"), judged, suspect):
                aside = _set_aside(workspace, run_dir / "results" / f"{key}__{variant}")
                print(f"optimize: {entry['name']} ({variant}) ran before on another tolerance "
                      f"for low-bit kernels; set aside in {aside}, optimized again")  # fmt: skip
                done = {}
            if done.get("exit_code") == 0 and workspace.is_dir():
                print(f"optimize: {entry['name']} ({variant}) ran before in {workspace}; "
                      "kept (remove it to run again)")  # fmt: skip
                continue
            if not repo.is_dir():
                status = {"skipped": f"kernel repo not found: {repo}"}
                status_path.write_text(json.dumps(status, indent=1) + "\n")
                print(f"optimize: {entry['name']} ({variant}): {status['skipped']}")
                continue
            cmd = x_forge_command(entry, variant, repo, workspace, opts,
                                   inmodel_flags(run_dir, entry, repo, opts))  # fmt: skip
            log = manifest.sidecar(workspace, ".log")
            print(
                f"optimize: {entry['name']} ({variant}) -> {workspace}\n  {shlex.join(cmd)}",
                flush=True,
            )
            if judged["low_bit"] or suspect:  # its trials' judgement, even if it never ends
                status_path.write_text(json.dumps({"judged": judged}, indent=1) + "\n")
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
                "judged": judged,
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
    from x_forge.frontend import collect, ir, manifest, prove
    from x_forge.frontend import fuse as fusion
    from x_forge.models import DSL
    from x_forge.skills import fuse as tool

    work = run_dir / "fuse"
    work.mkdir(parents=True, exist_ok=True)
    try:
        stacked = fusion.stack(prove.winners(run_dir / "results"), work / "stacked")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"fuse: the winning patches do not stack: {exc}", file=sys.stderr)
        return None
    results = run_dir / "results" / "summary.json"
    check = ["x-forge-skill", "fuse", "check", str(work / "fusions.json"), "--capture",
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
    # A fusion's trials are not built into the engine: none on a tolerance judged for that.
    named = run_dir / "names.json"
    ungated = (
        set(json.loads(named.read_text()).get("low_bit_repos") or []) if named.is_file() else set()
    )
    found = fusion.analysis(passed, cap, work, a.fuse_top, a.min_gain, ungated)
    path = manifest.emit(found, cap, capture_path, work)
    path = manifest.emit(
        found, cap, capture_path, work, inputs(path, work, a, python, turns, repos)
    )
    print(f"fuse: {len(passed)} passed, enabled: "
          f"{', '.join(e.name for e in found.entries if e.enabled) or 'none'} -> {path}")  # fmt: skip
    pairs = optimize(path, work, a, built=run_dir)
    return collect.collect(work, manifest.load(path), pairs)


def _session_env() -> dict:
    """This interpreter's bin first on PATH: the session's ``python`` and ``x-forge-skill``
    are then the ones running it, however ``run`` itself was started; the environment as it was
    before the framework's setup added to it."""
    env = {k: v for k, v in os.environ.items() if k not in _NODE_ENV}
    env.update({k: v for k, v in _NODE_ENV.items() if v is not None})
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
        "--engine", default=os.environ.get("X_FORGE_AGENT") or "claude",
        choices=("claude", "codex", "copilot", "dspy-agent"),
        help="the agent CLI (claude, codex, copilot) for every agent of the run, or dspy-agent for the "
        "kernels (default: $X_FORGE_AGENT, else claude)",
    )  # fmt: skip
    p.add_argument(
        "--device",
        help="xpu, cuda, ... (default: $X_FORGE_DEVICE, else the first device torch sees)",
    )
    p.add_argument("--max-turns", type=int, default=80)
    p.add_argument("--only", nargs="*", help="kernel names to run (default: every enabled)")
    p.add_argument(
        "--kernel-repos",
        help="directory holding the kernel repositories (default: run's agents clone them into "
        "<output>/kernel-repos; optimize uses that, else the directory beside this checkout)",
    )
    p.add_argument(
        "--compiler-flags",
        default=os.environ.get("X_FORGE_SYCL_FLAGS"),
        help="SYCL compile flags for sycl entries; {kernel_repo} expands (env X_FORGE_SYCL_FLAGS)",
    )


# ── entry ──────────────────────────────────────────────────────────────────


def _use_agent(a) -> None:
    """``--engine claude|codex`` drives the frontend agents too (they read X_FORGE_AGENT)."""
    from x_forge import agent_cli as agents

    if getattr(a, "engine", None) in agents.BACKENDS:
        os.environ["X_FORGE_AGENT"] = a.engine


def _use_device(a) -> None:
    """``--device``, else X_FORGE_DEVICE, else the first device torch sees; exported, so
    every step and the processes it starts (launchers, checks, calibration) use it."""
    from x_forge.frontend.profile import device

    a.device = a.device or device()
    os.environ["X_FORGE_DEVICE"] = a.device


_RUN: list = []  # (args, run_dir) of the `run` in progress, for its OUTCOME.md


def main(argv: list[str]) -> int:
    """The CLI. A `run` writes run_dir/OUTCOME.md at every exit (outcome.py)."""
    is_run = bool(argv) and argv[0] == "run"
    if is_run:
        _RUN.clear()
    code = _main(argv)
    if is_run and _RUN:
        from x_forge.frontend import outcome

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
        raise SystemExit(f"usage: x-forge {{{','.join(COMMANDS)}}} ...")
    command, rest = argv[0], argv[1:]
    if command != "calibrate":  # read before any trial is timed, not after the run
        from x_forge.config import noise_band

        try:
            noise_band()
        except ValueError as exc:
            print(f"x-forge: {exc}", file=sys.stderr)
            return 2
    passthrough: list[str] = []
    if "--" in rest:
        i = rest.index("--")
        rest, passthrough = rest[:i], rest[i + 1 :]

    if command == "port-time":
        return port_time(rest)

    if command == "calibrate":
        from x_forge.frontend import calibrate

        p = argparse.ArgumentParser(prog="x-forge calibrate")
        p.add_argument("-o", "--output", type=Path, help="default: the per-device cache")
        p.add_argument("--read-bytes", type=int, default=1 << 30, help="> the card's caches")
        p.add_argument("--matmul-n", type=int, default=8192, help="square matmul size")
        p.add_argument("--iters", type=int, default=20)
        p.add_argument("--dtypes", nargs="*", help="matmul dtypes to measure (default: all)")
        p.add_argument("--device", help="default: $X_FORGE_DEVICE, else the first torch sees")
        a = p.parse_args(rest)
        _use_device(a)
        _use_agent(a)
        return calibrate.main(a.output, a.read_bytes, a.matmul_n, a.iters, a.dtypes)

    if command == "abilities":
        # Before a capture, not inside one: a capture starts from a workload that must run,
        # and this starts from a model whose reference does more than the framework serves.
        # The listing tool is name-based and wrong in both directions (see the template), so
        # the step is an agent reading both trees, with the listing as its starting point.
        p = argparse.ArgumentParser(prog="x-forge abilities", allow_abbrev=False)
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
            "--engine", default=os.environ.get("X_FORGE_AGENT") or "claude",
            choices=("claude", "codex", "dspy-agent"),
            help="the agent CLI (default: $X_FORGE_AGENT, else claude)",
        )  # fmt: skip
        a = p.parse_args(rest)
        _use_agent(a)
        # No reference is a narrower question, not a missing argument: the fallback alone says
        # which modes this deployment can already run that the target cannot be asked for.
        if not a.reference and not a.reference_repo:
            print("abilities: no reference given -- the fallback is the only source of rows "
                  "and the only thing that could judge a port of one", flush=True)  # fmt: skip
        if a.sweep_only and a.verify:
            raise SystemExit("x-forge abilities: --sweep-only and --verify do opposite halves")
        if a.verify and not Path(a.verify).is_file():
            raise SystemExit(f"x-forge abilities: no {a.verify}")
        a.mode = "sweep" if a.sweep_only else "verify" if a.verify else "both"
        from x_forge.frontend.abilities import digest, merge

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

        from x_forge.skills.abilities import roots as name_roots

        where = name_roots(_sweep_roots(a.output, a.reference, a.repos, a.target),
                           a.framework_python)  # fmt: skip

        def names_hold(answer: dict) -> bool:
            # The names are what a run is told to name (--mode, a Slurm test): one that is not
            # the entry point in code would differ on the next sweep, so the sweep fails here.
            from x_forge.frontend.abilities import name_problems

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
        from x_forge.frontend import collect, manifest

        p = argparse.ArgumentParser(prog="x-forge optimize")
        p.add_argument("manifest", type=Path)
        _add_optimize_args(p)
        a = p.parse_args(rest)
        _use_device(a)
        _use_agent(a)
        a.passthrough = passthrough
        run_dir = a.manifest.resolve().parent
        pairs = optimize(a.manifest.resolve(), run_dir, a)
        summary = collect.collect(run_dir, manifest.load(a.manifest), pairs)
        print(summary.read_text())
        return 0

    # run: capture (agent) -> name (agent) -> analyze -> optimize -> collect [-> fuse] [-> prove]
    from x_forge.frontend import collect, manifest

    p = argparse.ArgumentParser(prog="x-forge run", allow_abbrev=False)
    p.add_argument("-o", "--output", type=Path, required=True, help="run directory")
    p.add_argument("--framework", required=True, help="what runs the model, by its "
                   "project's name: free text, handed to the agents")  # fmt: skip
    p.add_argument("--model", required=True, help="HF id or local path")
    p.add_argument("--framework-python",
                   help="the framework's interpreter, already installed; without it the setup "
                   "agent builds a venv for --framework on this device, from its own install "
                   "docs, and later runs reuse it")  # fmt: skip
    p.add_argument("--framework-source", metavar="URL[@REF]",
                   help="the repository the setup agent builds from, at a tag, branch or "
                   "commit (default: the framework's upstream, latest release)")  # fmt: skip
    p.add_argument("--framework-venv", type=Path, metavar="DIR",
                   help="where the setup agent builds it (default: "
                   "$X_FORGE_CACHE/frameworks/<framework>-<hash of the source>)")  # fmt: skip
    p.add_argument(
        "--framework-note", action="append", default=[], metavar="TEXT",
        help="a constraint the capture agent cannot discover: a setting this framework "
        "needs on this machine, and why. Repeatable. The code never reads it -- it is "
        "handed to the agent verbatim. Example: a stage option that swaps a decoder whose "
        "kernel has no build for this device, where the failure would land only after the "
        "whole run is paid for",
    )  # fmt: skip
    p.add_argument(
        "--reference-python",
        help="GPU torch + transformers, for a patch's reference tokens (default: the framework's)",
    )
    p.add_argument(
        "--port-rounds",
        type=int,
        default=2,
        metavar="N",
        help="when a ported mode's check fails, or warns, on how far it is from the reference "
        "and no baseline excuses it: at most N rounds of a diagnose session (accepts the port, "
        "or sends the judge back to fix it) and a check again (default 2; 0: no diagnosis)",
    )
    p.add_argument(
        "--port-max-usd",
        type=float,
        default=15.0,
        metavar="USD",
        help="cost limit of each judge and diagnose session of a port: past it, the session "
        "gets one short last turn to write its answer (default 15)",
    )
    p.add_argument(
        "--baseline-mode",
        action="append",
        default=[],
        metavar="MODE",
        help="a mode the framework already serves, to measure how far it is from the reference "
        "before the port (repeatable, best first; the port check takes the first that runs). "
        "Not given: chosen from the ability sweep by a fixed rule -- served, the same weights "
        "and outputs, inputs the new mode also takes",
    )
    p.add_argument(
        "--mode",
        dest="ability",
        help="the mode of the model to run, by its name in the ability sweep, exactly: the "
        "entry point in code, <module>:<Symbol>[arg=value] (e.g. "
        "pkg.module:Pipeline.generate), so it can be named before any sweep. A mode the framework does not serve is ported first, then "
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
        help="turn limit of every frontend agent (default: --max-turns)",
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
        "its port in the framework's stack (X-Forge --stack-python)"
    )  # fmt: skip
    _add_optimize_args(p)
    a = p.parse_args(rest)
    _use_device(a)
    # --input is sugar over the typed lists, folded in before anything reads them: the
    # workload, the ability choice and the capture prompt all want the kinds, not the flag.
    sort_inputs(a)
    from x_forge.frontend.dtypes import canonical, parse_quantization

    try:
        a.precision = a.precision if a.precision == "auto" else canonical(a.precision)
        a.kv_cache = a.kv_cache if a.kv_cache == "auto" else canonical(a.kv_cache)
        parse_quantization(a.quantization)
        from x_forge.frontend import rows

        given = {k: getattr(a, k) for k in rows.KEYS}
        if a.workload == "text" and (a.prompt is not None or a.negative_prompt is not None):
            raise ValueError("--prompt is for --workload vision or action; a text run's prompts are "
                             "--prompt-file")  # fmt: skip
        if a.workload != "text":
            text_only = {"--rows": a.rows, "--prompt-file": a.prompt_file,
                         "--kv-cache": a.kv_cache != "auto"}  # fmt: skip
            # Not `given`: that name holds the row keys read above and is used below.
            if text_given := [f for f, v in text_only.items() if v]:
                raise ValueError(f"{', '.join(text_given)}: for --workload text only")
            default = ACTION_PROMPT if a.workload == "action" else VISION_PROMPT
            a.prompt = default if a.prompt is None else a.prompt
        if a.workload == "action" and not a.input_image:
            raise ValueError("--workload action needs --input-image: a policy acts on what it sees")
        if a.workload == "action" and a.negative_prompt is not None:
            raise ValueError("--negative-prompt is for --workload vision")
        if a.workload != "action" and a.state is not None:
            raise ValueError("--state is for --workload action")
        if a.state is not None and (
            not Path(a.state).is_file() or Path(a.state).suffix.lower() not in (".npy", ".json")
        ):
            raise ValueError(f"--state {a.state}: not a .npy or .json file")
        if a.framework_python and (a.framework_source or a.framework_venv):
            raise ValueError("--framework-source and --framework-venv are for the setup agent, "
                             "which builds the framework only without --framework-python")  # fmt: skip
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
    # Without --kernel-repos, a fresh directory the agents clone what they need into; a run
    # begun before there was one (patched or captured) keeps the directory it began with.
    fresh = run_dir / "kernel-repos"
    began = [run_dir / "capture.json", run_dir / "stack.json", *run_dir.glob("patch-*")]
    old = not fresh.is_dir() and any(p.exists() for p in began)
    a.kernel_repos = a.kernel_repos or str(REPO_DIR.parent if old else fresh)
    repos = Path(a.kernel_repos).resolve()
    repos.mkdir(parents=True, exist_ok=True)
    # Before an agent is started and a model is loaded: a missing input image would
    # otherwise surface as a launcher failure minutes in, blamed on the framework.
    missing = [x for f in INPUT_FIELDS.values() for x in (getattr(a, f, None) or [])
               if not Path(x).is_file()]  # fmt: skip
    if missing:
        print(f"run: no such input file: {', '.join(missing)}", file=sys.stderr)
        return 1
    # Without an interpreter, an agent builds one: every run, so its env and notes apply.
    framework_python = a.framework_python or setup(a, run_dir, turns)
    if framework_python is None:
        print("run: stopped before capture (no framework environment)", file=sys.stderr)
        return 1
    stack = run_dir / "stack.json"  # a patched framework, when one was needed
    python = json.loads(stack.read_text())["python"] if stack.is_file() else framework_python
    # The run's inputs (runtime.inputs): a copy in the run dir, so every agent and gate reads
    # one stable path, tied by its sha256. Room for other kinds (images, observations).
    a.inputs = {}
    if a.prompt_file:
        from x_forge.skills.capture import _sha256

        prompts = run_dir / "inputs" / "prompts.txt"
        prompts.parent.mkdir(parents=True, exist_ok=True)
        if not prompts.is_file() or prompts.read_bytes() != Path(a.prompt_file).read_bytes():
            shutil.copyfile(a.prompt_file, prompts)
        a.inputs = {"prompts": {"file": str(prompts), "sha256": _sha256(prompts)}}
    code = swept_abilities(a, run_dir, turns, framework_python)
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
    capture_path, asked = run_dir / "capture.json", run_dir / "capture-request.json"
    if not capture_path.is_file():
        run_dir.mkdir(parents=True, exist_ok=True)
        asked.write_text(json.dumps(_wanted(a), indent=1) + "\n")  # what this capture is of
        code, python = capture(a, python, run_dir, turns, repos)
        if code != 0:
            why = f"killed by signal {-code}" if code < 0 else f"exit {code}"
            print(f"run: stopped before analysis ({why})", file=sys.stderr)
            return code if code > 0 else 1
    from x_forge.frontend import ir

    cap = ir.load(capture_path)  # once; the parse with names below rewrites it for analyze
    problem = _not_this_run(a, cap)
    if problem and asked.is_file() and json.loads(asked.read_text()) == _wanted(a):
        # Captured for exactly this run, so the launcher recorded it wrong: its agent fixes it.
        print(f"run: {problem}; back to the capture agent", file=sys.stderr)
        code, python = capture(a, python, run_dir, turns, repos, refused=[problem])
        if code != 0:
            return code if code > 0 else 1
        cap = ir.load(capture_path)
        problem = _not_this_run(a, cap)
    if problem:
        print(f"run: {capture_path}: {problem}; remove it to capture again", file=sys.stderr)
        return 1
    if a.calibration:
        a.calibration = calibrate_missing(a.calibration, cap, run_dir)
    code, python = name_and_read(a, cap, run_dir, python, turns, repos)
    if code != 0:
        return code
    if len(a.rows) <= 1:  # an earlier run of several rows in this directory is not this one
        (run_dir / "rows" / "capture.json").unlink(missing_ok=True)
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
              "compares time, and the patch against its torch path again, which a kernel "
              "both paths run does not change. A kernel can pass its tolerance and still shift the "
              "output over the denoising steps, so look at the images or actions before "
              "using any patch from this run.")  # fmt: skip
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
        from x_forge.frontend import prove

        section = prove.prove(run_dir, recapture, python, a.prove_repeat, turns)
        summary.write_text(summary.read_text() + "\n" + section)
    print(summary.read_text())
    return 0
