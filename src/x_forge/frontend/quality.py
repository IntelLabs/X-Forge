"""Output quality A/B for `patch check` on a non-text workload: is the patched arm's output
still right? Arm A is the framework's own path, arm B the patched one, from the artifacts the
launcher saved. The stages, each optional (`_STAGES` holds the files and limits):

| stage         | file (first match)                                  | role   |
|---------------|-----------------------------------------------------|--------|
| `prompt`      | `prompt_embeds.npy`                                 | gate   |
| `step1`       | `latent_step1.npy`                                  | gate   |
| `step1_image` | the 1-step picture, when no latent was saved        | gate   |
| `latent`      | `latent_final.npy`                                  | guard  |
| `image`       | `frames/*.npy` (all frames), else `raw_image.png`   | report |
| `actions`     | `actions.npy` (a policy's returned actions)         | report |
| `audio`       | `output.wav` (the waveform)                         | record |
| `audio_mel`   | `output.wav` (its log-mel spectrum)                 | gate   |
| `mask`        | `mask.png`, `mask/*.npy`                            | report |
| `text`        | `output.txt`                                        | report |

The **gate** decides pass or fail: one denoise step, before rounding is amplified. A **guard**
fails only on a catastrophe (NaN, a different shape, a difference past its hard limit), since a
defect that needs many steps or lives in the VAE cannot show at step 1. A **report** stage only
warns, but for the same catastrophe. A **record** stage (the audio waveform) is measured and
kept, and decides nothing: the sound is gated by its spectrum (`audio_mel`). If no gate artifact
exists, the guard becomes the gate and the section says so.

Order of judgement, per stage:

1. **Hashes.** One hash per arm and the two equal -> `identical`, pass, nothing measured.
2. **Against a float32 reference** (`<prove>/reference/<stage>.<ext>`, same seed and steps), when
   one exists: the error of every run against it, then `max(e_B) <= max(e_A) * (1 + margin)`
   passes, `min(e_B) > max(e_A)` fails, and a B inside A's own spread passes. Both arms round, so
   the distance to the reference is the only measure that says which arm is *better*; A vs B alone
   mixes two errors.
3. **Absolute limits**, when there is no reference: a documented convention, not a measurement.
   Printed as such.

Linear error is averaged, never dB (a logarithm); dB is derived once, for the report.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

# (stage, role, file patterns, metric, warn, hard) -- warn/hard are the absolute convention of
# step 3, in the stage's metric. "rel" is relative squared error, "psnr" is dB (bigger is better).
_STAGES = (
    # The prompt embedding is one small tensor, and a patch to a shared op (`linear`) reaches the
    # text encoder as well as the transformer. So it is always compared: identical here is what
    # makes "hold the embedding fixed and judge the transformer alone" a safe shortcut.
    ("prompt", "gate", "check", ("prompt_embeds.npy", "raw/prompt_embeds.npy"), "rel", 1e-3, 1e-1),
    ("step1", "gate", "check", ("latent_step1.npy", "raw/latent_step1.npy"), "rel", 1e-3, 1e-1),
    # A framework that cannot hand out a latent still gives the 1-step picture, which is the same
    # idea with the VAE on the end: no amplification, so it gates when no latent was saved.
    ("step1_image", "gate", "check",
     ("frames/*.npy", "raw/frames/*.npy", "output.png", "raw/output.png", "raw_image.png"),
     "psnr", 40.0, 25.0),
    ("latent", "guard", "check", ("latent_final.npy", "raw/latent_final.npy"), "rel", 1e-2, 1e-1),
    ("image", "report", "timed",
     ("frames/*.npy", "raw/frames/*.npy", "raw_image.png", "output.png", "raw/output.png"),
     "psnr", 40.0, 25.0),
    # A policy's actions, as returned: its latents are the action latents, so the stages above
    # gate it, and this reports what the robot would be sent.
    ("actions", "report", "timed", ("actions.npy", "raw/actions.npy"), "rel", 1e-2, 1e-1),
    # Audio gates rather than reports, and at a tighter PSNR than a picture, because the two
    # ways a model emits it differ in kind. A generated waveform is as inexact as a picture.
    # But a mode that conditions on a sound file passes that file *through* -- it never
    # decodes one -- so there the samples are the input's own and anything short of identical
    # (differing 0.0 in the record) is a defect, not a rounding. One threshold cannot tell
    # those apart, so it is set where a vocoded waveform still passes and reported with
    # `differing`, which says which of the two this run was.
    # Recorded, never a gate (12-14): a waveform compare fails two vocoders that make the same
    # sound with another phase, and Dub-It's port sat 47.7 dB off the official code beside the
    # framework's 53.5 dB while the spectrum, what is heard, was as close as the framework's.
    ("audio", "record", "timed", ("output.wav", "raw/output.wav"), "psnr", 60.0, 30.0),
    # The same sound as a log-mel spectrogram: what is heard, without the phase. Two vocoders,
    # or the framework against the model's own code, can give one sound with a different phase,
    # and the waveform PSNR then says 15 dB for audio that sounds the same. The spectrum does
    # not move with the phase, so it is the view that can tell "sounds the same" from "is
    # another sound". It gates the sound, passed through or generated: either way the port is
    # held to the reference running the same mode, which passes through or edits alike.
    ("audio_mel", "gate", "timed", ("output.wav", "raw/output.wav"), "psnr", 30.0, 20.0),
    # A mask a mode returns (segmentation, a matte) is a picture of one channel, judged as one.
    ("mask", "report", "timed", ("mask.png", "raw/mask.png", "mask/*.npy", "raw/mask/*.npy"),
     "psnr", 40.0, 25.0),
    # Text a mode returns (a caption, an enhanced prompt). It has no peak and no shape, so
    # "rel" is the share of characters that differ (1 - difflib's ratio). One sampled token
    # that changes moves every token after it, so the hard limit is half the text: past that
    # it is another answer, short of it the same answer worded apart.
    ("text", "report", "timed", ("output.txt", "raw/output.txt"), "rel", 0.05, 0.5),
)  # fmt: skip
MARGIN = 0.1  # how much worse than A's worst run B's worst run may be, against the reference
# Gate stages of another output than the picture chain (prompt, latents, picture): they gate
# beside the earliest picture-chain stage and never stop a later one being promoted.
_SEPARATE_GATES = ("audio_mel",)


def _find(d: Path, patterns: tuple[str, ...]) -> Path | None:
    for p in patterns:
        hits = sorted(d.glob(p)) if "*" in p else ([d / p] if (d / p).is_file() else [])
        if hits:
            return hits[0]
    return None


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _frames_of(p: Path) -> list[Path] | None:
    """Every frame beside a ``frames/*.npy`` hit, in order; None for any other artifact.

    A video is judged on all its frames. Only the first was, because a pattern's first match
    stood for the stage: SGLang VACE's port sat 29.4 dB from diffusers on frame 0 -- its worst
    -- and 31.5 dB over all 17, its baseline 42.2 on frame 0 and 39.4 on its worst. A defect
    that starts at a later frame (a mask or a control video applied from frame 2 on) was
    never looked at.
    """
    if p.suffix == ".npy" and p.parent.name == "frames":
        return sorted(p.parent.glob("*.npy"))
    return None


def _hash(p: Path) -> str:
    """One artifact's hash; a video's is over all its frames, in order."""
    frames = _frames_of(p)
    if not frames:
        return _sha256(p)
    h = hashlib.sha256()
    for f in frames:
        h.update(_sha256(f).encode())
    return h.hexdigest()


def _read_artifact(p: Path, read):
    """``read(p)``, or for a video every frame stacked: (data, peak, number of frames)."""
    import numpy as np

    frames = _frames_of(p)
    if not frames:
        data, peak = read(p)
        return data, peak, None
    got = [read(f) for f in frames]
    if len({g[0].shape for g in got}) != 1:  # frames of one video differ in shape: say so
        return got[0][0], got[0][1], -len(got)
    return np.stack([g[0] for g in got]), got[0][1], len(got)


def _video_metrics(data, base, peak, metric: str) -> dict:
    """A video against another: the stage's value is its WORST frame, and the value over all
    frames together and each frame's are recorded beside it."""
    out = _metrics(data, base, peak)
    if "shape" in out or getattr(data, "ndim", 0) < 1 or len(data) < 2:
        return out
    p = peak if peak is not None else float(abs(base).max())
    per = [_metrics(x, y, p).get(metric) for x, y in zip(data, base, strict=True)]
    if any(v is None for v in per):
        return out
    worst = max(per) if metric == "rel" else min(per)
    out.update({"all_frames": out[metric], metric: worst, "worst_frame": per.index(worst),
                "frames": [round(v, 4) if v != float("inf") else v for v in per]})  # fmt: skip
    return out


def _wav_samples(p: Path):
    """A WAV as float64 samples in [-1, 1], shaped (channels, samples), and its rate."""
    import wave

    import numpy as np

    with wave.open(str(p), "rb") as f:
        width, channels, rate = f.getsampwidth(), f.getnchannels(), f.getframerate()
        raw = f.readframes(f.getnframes())
    kinds = {1: np.uint8, 2: np.int16, 4: np.int32}
    if width not in kinds:
        raise ValueError(f"{p}: {width * 8}-bit WAV is not one this check reads")
    data = np.frombuffer(raw, dtype=kinds[width]).astype(np.float64)
    if width == 1:  # 8-bit WAV is unsigned, centred on 128
        data = data - 128.0
    full = float(2 ** (8 * width - 1))
    return (data / full).reshape(-1, channels).T, rate


def _wav(p: Path):
    """A WAV as float64 samples in [-1, 1], shaped (channels, samples), and its peak.

    Audio is the third output kind and the only one with no lossless image of itself: a
    picture compares as pixels and a latent as floats, while a waveform arrives through a
    container that fixes its rate and sample width. Both of those are part of being equal --
    a run that returns the right samples at the wrong rate is not a match -- so the rate is
    carried in the shape and a difference in it reads as a shape mismatch, which every
    metric already refuses.
    """
    import numpy as np

    data, rate = _wav_samples(p)
    # The rate rides in the array as one extra row, holding the rate itself. Samples are in
    # [-1, 1], so a rate that disagrees puts tens of thousands into the difference and no
    # threshold can pass it -- 48000 against 24000 reads as -83 dB. A rate that agrees
    # contributes nothing to the difference; it only dilutes the mean by one row in
    # channels+1, worth +1.8 dB on stereo, which the thresholds have room for.
    return np.vstack([data, np.full((1, data.shape[1]), float(rate))]), 1.0


MEL_FLOOR_DB = 100.0  # bands quieter than -100 dB full scale read as the floor


def _mel_filters(rate: int, n_fft: int, n_mels: int):
    """Triangular filters on the HTK mel scale, 0 Hz to Nyquist: (n_mels, n_fft // 2 + 1)."""
    import numpy as np

    def mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    edges = 700.0 * (10 ** (np.linspace(0, mel(rate / 2), n_mels + 2) / 2595.0) - 1.0)
    bins = np.linspace(0, rate / 2, n_fft // 2 + 1)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up = (bins - lo) / np.maximum(mid - lo, 1e-9)
    down = (hi - bins) / np.maximum(hi - mid, 1e-9)
    return np.clip(np.minimum(up, down), 0.0, None)


def _mel(p: Path, n_fft: int = 1024, hop: int = 256, n_mels: int = 80):
    """A WAV as a log-mel spectrogram in dB above a -100 dB floor, (channels, frames, mels).

    The window is scaled to the rate (1024 samples at 48 kHz, ~21 ms), so the bands mean the
    same at every rate. Levels are against full scale, not the file's own peak: a run that is
    quieter by 6 dB is a different sound, and normalising would hide that. The peak handed
    on is the floor's depth, so PSNR here is the RMS error per band against that range.
    """
    import numpy as np

    data, rate = _wav_samples(p)
    n = max(64, round(n_fft * rate / 48000))
    h = max(16, round(hop * rate / 48000))
    if data.shape[1] < n:
        data = np.pad(data, ((0, 0), (0, n - data.shape[1])))
    frames = 1 + (data.shape[1] - n) // h
    idx = np.arange(n)[None, :] + h * np.arange(frames)[:, None]
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(data[:, idx] * win, axis=-1)) ** 2 / (win**2).sum()
    power = spec @ _mel_filters(rate, n, n_mels).T
    db = 10.0 * np.log10(np.maximum(power, 1e-30))
    return np.clip(db + MEL_FLOOR_DB, 0.0, None), MEL_FLOOR_DB


def audio_sanity(p: Path) -> dict:
    """Facts about one WAV that hold without a second run, and what is wrong with them.

    Every compare is A against B, so two arms that are both silent are "identical" and pass.
    These are absolute: a rate no player uses, an empty or near-empty clip, silence. Clipping
    is reported, not failed -- a loud generated clip may touch full scale on its own.
    """
    import numpy as np

    data, rate = _wav_samples(p)
    seconds = data.shape[1] / rate if rate else 0.0
    peak = float(np.abs(data).max()) if data.size else 0.0
    rms = float(np.sqrt((data**2).mean())) if data.size else 0.0
    out = {
        "rate": rate, "channels": int(data.shape[0]), "seconds": round(seconds, 3),
        "peak_dbfs": round(20 * np.log10(peak), 1) if peak else None,
        "rms_dbfs": round(20 * np.log10(rms), 1) if rms else None,
        "clipped": float((np.abs(data) >= 0.999).mean()) if data.size else 0.0,
    }  # fmt: skip
    problems = []
    if not 8000 <= rate <= 192000:
        problems.append(f"rate {rate} Hz is not an audio rate")
    if data.shape[0] not in (1, 2):
        problems.append(f"{data.shape[0]} channels")
    if seconds < 0.1:
        problems.append(f"{seconds:.3f} s long: no sound to judge")
    elif peak < 1e-3:
        problems.append("silent: no sample above -60 dB full scale")
    out["problems"] = problems
    return out


def _read(p: Path):
    """The artifact as float64. An 8-bit PNG rounds away small differences; a .npy does not."""
    import numpy as np

    if p.suffix == ".npy":
        return np.load(p).astype(np.float64), None
    if p.suffix == ".wav":
        return _wav(p)
    if p.suffix == ".txt":
        return p.read_text(errors="replace").strip(), None
    from PIL import Image

    return np.asarray(Image.open(p).convert("RGB")).astype(np.float64), 255.0


def _metrics(x, y, peak: float | None) -> dict:
    """x against y: relative squared error, and PSNR when the data has a known peak."""
    import numpy as np

    if isinstance(x, str):
        from difflib import SequenceMatcher

        rel = 1.0 - SequenceMatcher(None, x, y, autojunk=False).ratio() if x != y else 0.0
        return {"rel": rel, "differing": rel, "nan": False, "psnr": None,
                "chars": [len(x), len(y)]}  # fmt: skip
    if x.shape != y.shape:
        return {"shape": [list(x.shape), list(y.shape)]}
    d = x - y
    mse = float((d**2).mean())
    power = float((y**2).mean())
    out = {
        "rel": mse / power if power else float("inf"),
        "mse": mse,
        "max_abs": float(np.abs(d).max()),
        "differing": float((np.abs(d) > 0).mean()) if d.size else 0.0,
        "nan": bool(not np.isfinite(x).all()),
    }
    p = peak if peak is not None else float(np.abs(y).max())
    out["psnr"] = float("inf") if mse == 0 else 10.0 * np.log10(p * p / mse) if p else None
    return out


def _worse(metric: str, a: float, b: float) -> bool:
    """Is b worse than a, in this metric's direction?"""
    return b > a if metric == "rel" else b < a


def _judge(stage: dict, metric: str, warn: float, hard: float, margin: float = MARGIN) -> dict:
    """Fill in verdict and why, from the hashes, the reference errors or the absolute limits."""
    a, b = stage["a"], stage["b"]
    if not a or not b:
        return {**stage, "verdict": "absent", "why": "the stage's artifact is missing in an arm"}
    broken = sorted({p for r in b for p in r.get("sound", {}).get("problems", [])})
    if broken:
        # Before the hashes: two arms that are both silent are byte-identical and say nothing.
        return {**stage, "verdict": "fail", "why": "B's sound: " + "; ".join(broken)}
    ha, hb = {r["sha256"] for r in a}, {r["sha256"] for r in b}
    stage["deterministic"] = {"a": len(ha) == 1, "b": len(hb) == 1}
    if len(ha) == 1 and ha == hb:
        return {**stage, "verdict": "identical", "why": "every run of both arms is byte-identical"}
    bad = [
        r
        for r in a + b
        if r.get("ref", {}).get("nan") or r.get("ab", {}).get("nan") or r.get("ab", {}).get("shape")
    ]
    if bad:
        return {**stage, "verdict": "fail", "catastrophe": True,
                "why": "not a number, or a different shape"}  # fmt: skip
    ea = [r["ref"][metric] for r in a if r.get("ref", {}).get(metric) is not None]
    eb = [r["ref"][metric] for r in b if r.get("ref", {}).get(metric) is not None]
    if len(ea) == len(a) and len(eb) == len(b) and ea and eb:
        # Against the float32 reference. "Worst" is the conservative end of each arm's band.
        wa, wb = (max(ea), max(eb)) if metric == "rel" else (min(ea), min(eb))
        best_b = min(eb) if metric == "rel" else max(eb)
        spread = abs(max(ea) - min(ea))
        # One margin for both: a squared error (1 + margin) times A's is a PSNR
        # 10 log10(1 + margin) dB below A's.
        db = 10 * math.log10(1 + margin)
        allow = wa * (1 + margin) if metric == "rel" else wa - db
        stage["reference"] = {"a": ea, "b": eb, "a_spread": spread}
        if not _worse(metric, allow, wb):
            within = (
                f"{margin:.0%}"
                if metric == "rel"
                else f"{db:.2f} dB ({margin:.0%} in squared error)"
            )
            return {**stage, "verdict": "pass",
                    "why": f"B's worst run ({wb:.4g}) is within {within} of A's worst "
                           f"({wa:.4g}) against the float32 reference"}  # fmt: skip
        if _worse(metric, wa, best_b):
            return {**stage, "verdict": "fail",
                    "why": f"every B run ({best_b:.4g}) is further from the float32 reference "
                           f"than A's worst ({wa:.4g})"}  # fmt: skip
        return {**stage, "verdict": "inconclusive",
                "why": "A's and B's bands against the float32 reference overlap"}  # fmt: skip
    # No reference: the absolute convention, on A against B.
    vals = [r["ab"][metric] for r in b if r.get("ab", {}).get(metric) is not None]
    if not vals:
        return {**stage, "verdict": "absent", "why": f"no {metric} between the arms"}
    worst = max(vals) if metric == "rel" else min(vals)
    stage["ab_worst"] = worst
    inside = stage.get("a_spread_ab")
    if inside is not None and not _worse(metric, inside, worst):
        return {**stage, "verdict": "pass",
                "why": f"A vs B ({worst:.4g}) is inside A's own spread ({inside:.4g})"}  # fmt: skip
    if _worse(metric, hard, worst):
        return {**stage, "verdict": "fail", "catastrophe": True,
                "why": f"A vs B ({worst:.4g}) is past the hard limit {hard:.4g} "
                       f"(a convention, no float32 reference was given)"}  # fmt: skip
    if _worse(metric, warn, worst):
        return {**stage, "verdict": "warn",
                "why": f"A vs B ({worst:.4g}) is past {warn:.4g} but not the hard limit "
                       f"{hard:.4g} (a convention, no float32 reference was given)"}  # fmt: skip
    return {**stage, "verdict": "pass",
            "why": f"A vs B ({worst:.4g}) is within {warn:.4g} "
                   f"(a convention, no float32 reference was given)"}  # fmt: skip


def _stage(name: str, patterns, metric: str, dirs: dict[str, list[Path]], ref: Path | None,
           read=_read) -> dict:  # fmt: skip
    """Read one stage's artifacts in both arms, hash them, and measure what can be measured."""
    out: dict = {"stage": name, "a": [], "b": [], "metric": metric}
    found = {arm: [f for d in ds if (f := _find(d, patterns))] for arm, ds in dirs.items()}
    if not found.get("A") or not found.get("B"):
        return out
    ref_data = read(ref) if ref and ref.is_file() else None
    base = _read_artifact(found["A"][0], read)
    for arm, key in (("A", "a"), ("B", "b")):
        for f in found[arm]:
            row = {"file": str(f), "sha256": _hash(f)}
            if f.suffix == ".wav":
                row["sound"] = audio_sanity(f)
            data, peak, n = _read_artifact(f, read)
            if n is not None:
                row["frames"] = abs(n)
            if ref_data is not None:
                # A reference of one frame is held against the first; one of the whole video,
                # against all of them.
                one = n and getattr(ref_data[0], "shape", None) == data.shape[1:]
                row["ref"] = _metrics(data[0] if one else data, ref_data[0], ref_data[1] or peak)
            if n is not None and n < 0:
                row["ab"] = {"shape": ["frames of different shapes", abs(n)]}
            elif n is not None and base[2] == n:
                row["ab"] = _video_metrics(data, base[0], base[1] or peak, metric)
            else:
                row["ab"] = _metrics(data, base[0], base[1] or peak)
            out[key].append(row)
    # A's own run-to-run spread in the same metric: the floor, and a lower limit on any tolerance.
    own = [r["ab"][metric] for r in out["a"][1:] if r.get("ab", {}).get(metric) is not None]
    if own:
        out["a_spread_ab"] = max(own) if metric == "rel" else min(own)
    if ref is not None:
        out["reference_file"] = str(ref)
    return out


def quality(
    prove_dir: Path,
    dirs: dict[str, list[Path]],
    check_dirs: dict[str, list[Path]] | None = None,
    margin: float = MARGIN,
) -> dict:
    """Judge every stage found under the arms' directories.

    ``dirs``: the timed captures, {"A": [dirs], "B": [...]} -- the image comes from these, so the
    picture judged is the one the measured run made. ``check_dirs``: the short correctness runs
    (``X_FORGE_CHECK``), which hold the latents. Writes quality.json; returns the record.
    """
    ref_dir = prove_dir / "reference"
    stages = []
    for name, role, source, patterns, metric, warn, hard in _STAGES:
        stem = "audio" if name == "audio_mel" else name  # one reference WAV, two views of it
        ref = (_find(ref_dir, (f"{stem}.npy", f"{stem}.png", f"{stem}.wav", f"{stem}.txt"))
               if ref_dir.is_dir() else None)  # fmt: skip
        st = _stage(name, patterns, metric, (check_dirs or {}) if source == "check" else dirs, ref,
                    _mel if name == "audio_mel" else _read)  # fmt: skip
        st["role"] = role
        stages.append(_judge(st, metric, warn, hard, margin))
    # The step-1 latent gates. Without it the guard decides, and without that the image does;
    # a promoted stage says so, because it is a blunter view of the same question.
    # The sound gates beside that chain, never in place of it: a run that saved a WAV but no
    # step-1 artifact still promotes its latent or picture, or a picture that fails against
    # the reference would be hidden behind a sound that passes.
    beside = [s for s in stages if s["stage"] in _SEPARATE_GATES and s["verdict"] != "absent"]
    gates: list[dict] = []
    for role in ("gate", "guard", "report"):
        gates = [s for s in stages if s["role"] == role and s["verdict"] != "absent"
                 and s["stage"] not in _SEPARATE_GATES]  # fmt: skip
        if gates:
            if role != "gate":
                for s in gates:
                    s["role"] = f"{role}, promoted to gate: no earlier artifact"
            break
    gates += beside
    # Several gate stages: the worst of them decides, so a clean prompt embedding cannot cover a
    # bad latent. A guard or report stage fails the whole thing only on a catastrophe.
    rank = ("fail", "inconclusive", "warn", "pass", "identical")
    # A "record" stage is measured and written down, and decides nothing.
    fails = [s for s in stages if s["verdict"] == "fail" and s["role"] != "record"
             and (s in gates or s.get("catastrophe"))]  # fmt: skip
    verdict = (
        "fail" if fails
        else min((s["verdict"] for s in gates), key=rank.index, default="absent")
    )  # fmt: skip
    record = {"verdict": verdict, "margin": margin, "stages": stages}
    prove_dir.mkdir(parents=True, exist_ok=True)
    (prove_dir / "quality.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def summary(record: dict) -> str:
    """The `## In model` lines for SUMMARY.md."""
    if record["verdict"] == "absent":
        return "output quality: not judged (the launcher saved no comparable output)"
    lines = [f"output quality: **{record['verdict']}**"]
    for s in record["stages"]:
        if s["verdict"] == "absent":
            continue
        m = s["metric"]
        worst = s.get("ab_worst")
        extra = f", A vs B {m} {worst:.4g}" if worst is not None else ""
        if not all(s.get("deterministic", {}).values()):
            extra += " (an arm is not reproducible run to run)"
        lines.append(f"- `{s['stage']}` ({s['role']}): {s['verdict']} -- {s['why']}{extra}")
    return "\n".join(lines)
