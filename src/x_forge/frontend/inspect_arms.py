"""Where two arms' outputs differ, and whether the difference has a shape: `patch inspect`.

The port check says how far the port is from the reference, stage by stage. It does not say
where the gap is, or what it looks like, and that is what tells arithmetic from a defect:
rounding is a fine, even noise over the whole output; a defect has structure -- a shift, an
offset, one region, a start frame, a time delay, one band, some rows only. This module
measures that for every output kind the check compares, and draws it, so the session that
diagnoses a port starts from the evidence and not from zero. It runs no model: it reads the
arms' saved outputs ($OUT of generate.sh).

| output          | file (first match, as the check finds it)  | sheet                        |
|-----------------|--------------------------------------------|------------------------------|
| `image`         | `frames/*.npy`, else the picture           | worst frames: port, ref, err |
| `audio`         | `output.wav`                               | spectrograms and difference  |
| `mask`          | `mask.png`, `mask/*.npy`                   | worst frame: port, ref, XOR  |
| `text`          | `output.txt`                               | none                         |
| `actions`       | `actions.npy`                              | port and ref per dimension   |
| `prompt_embeds` | `prompt_embeds.npy`                        | error over rows x channels   |
| `latent_step1`  | `latent_step1.npy`                         | error over rows x channels   |
| `latent_final`  | `latent_final.npy`                         | error over rows x channels   |

Each output gets ``structured`` and ``structure`` (the reasons); the thresholds are the
constants below. A pattern points to a cause; it proves none.
"""

from __future__ import annotations

import argparse
import difflib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from x_forge.frontend import quality

# What counts as structure. Each is chosen so a fine, even noise stays under it.
OFFSET_OVER_STD = 0.5  # |mean of the difference| above this share of its spread: an offset
REGION_TOP = 0.10  # the share of 16x16 tiles that "one region" means...
REGION_SHARE = 0.5  # ...and the share of the error energy those tiles must hold
TILE = 16
START_OVER_LOW = 2.0  # a frame (or window) above 2x the quiet level starts a gap...
START_STAYS = 0.8  # ...when at least this share of the frames after it stay above it
ROWS_SHARE = 0.2  # error energy (80% of it) in fewer than this share of rows: rows only
ROWS_ENERGY = 0.8
MIN_ROWS = 5  # fewer rows than this: no rows-only verdict
BAND_SHARE = 0.5  # one audio band holding more than this share of the relative error
BANDS = 8
LOUDNESS_DB = 1.0  # RMS level of the port off by more than this
AUDIO_WINDOW_S = 0.05
MAX_DELAY_S = 0.5
MASK_INTERIOR = 0.01  # share of a mask's interior pixels that differ (edges are rounding)
PANEL = 384  # widest panel on a sheet, in pixels
HEATMAP = 512

OUTPUTS = (
    ("image", ("frames/*.npy", "raw/frames/*.npy", "output.png", "raw/output.png",
               "raw_image.png")),
    ("audio", ("output.wav", "raw/output.wav")),
    ("mask", ("mask/*.npy", "raw/mask/*.npy", "mask.png", "raw/mask.png")),
    ("text", ("output.txt", "raw/output.txt")),
    ("actions", ("actions.npy", "raw/actions.npy")),
    ("prompt_embeds", ("prompt_embeds.npy", "raw/prompt_embeds.npy")),
    ("latent_step1", ("latent_step1.npy", "raw/latent_step1.npy")),
    ("latent_final", ("latent_final.npy", "raw/latent_final.npy")),
)  # fmt: skip

_README = {
    "image": "per-frame PSNR, worst frames, shift, colour offset, one-region share, start frame",
    "audio": "error per 50 ms window, per band, delay, loudness offset",
    "mask": "IoU, differing pixels, edges against inside, per frame",
    "text": "first differing token, token edit distance, share matching",
    "actions": "error per dimension and over time, offset, delay",
    "prompt_embeds": "error per row, per channel (per latent frame when 5-D), rows only",
    "latent_step1": "error per row, per channel (per latent frame when 5-D), rows only",
    "latent_final": "error per row, per channel (per latent frame when 5-D), rows only",
}


def _r(v, n: int = 4):
    if v is None or isinstance(v, (bool, str)):
        return v
    v = float(v)
    return v if math.isinf(v) or math.isnan(v) else round(v, n)


def _sequence(d: Path, patterns) -> list[Path] | None:
    """The artifact's files in order: every frame of a frames/ or mask/ folder, else one."""
    hit = quality._find(d, patterns)
    if hit is None:
        return None
    if hit.suffix == ".npy" and hit.parent.name in ("frames", "mask"):
        return sorted(hit.parent.glob("*.npy"))
    return [hit]


def _image(p: Path, gray: bool = False):
    """One frame as float64 (H, W, C), and the peak its values are against."""
    if p.suffix == ".npy":
        a = np.asarray(np.load(p, mmap_mode="r"), dtype=np.float64)
        while a.ndim > 3 and a.shape[0] == 1:
            a = a[0]
        if a.ndim == 3 and a.shape[0] in (1, 3, 4) and a.shape[-1] not in (1, 3, 4):
            a = np.moveaxis(a, 0, -1)
        if a.ndim == 2:
            a = a[..., None]
        return (a.mean(-1, keepdims=True) if gray else a), None
    from PIL import Image

    img = Image.open(p).convert("L" if gray else "RGB")
    a = np.asarray(img).astype(np.float64)
    return (a[..., None] if a.ndim == 2 else a), 255.0


def _to_uint8(a, lo: float, hi: float):
    x = (np.clip(a, lo, hi) - lo) / max(hi - lo, 1e-12)
    x = (x * 255).round().astype(np.uint8)
    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]
    if x.ndim == 3 and x.shape[-1] == 4:
        x = x[..., :3]
    return x


def _range(a) -> tuple[float, float]:
    """Display range of a frame: [-1, 1], [0, 1] or [0, 255], by its values."""
    lo, hi = float(a.min()), float(a.max())
    if lo < -0.01 and lo >= -1.01 and hi <= 1.01:
        return -1.0, 1.0
    if hi <= 1.01 and lo >= -0.01:
        return 0.0, 1.0
    return 0.0, 255.0 if hi <= 255.5 else hi


def _colormap(x):
    """[0, 1] -> RGB uint8: black, purple, red, yellow, white."""
    stops = np.array([[0, 0, 0], [80, 18, 123], [212, 48, 60], [251, 180, 26], [252, 255, 164]],
                     dtype=np.float64)  # fmt: skip
    x = np.clip(np.nan_to_num(x), 0, 1) * (len(stops) - 1)
    i = np.minimum(x.astype(int), len(stops) - 2)
    f = (x - i)[..., None]
    return ((1 - f) * stops[i] + f * stops[i + 1]).round().astype(np.uint8)


def _heat(err2d):
    top = float(np.percentile(err2d, 99.5)) if err2d.size else 0.0
    return _colormap(err2d / top if top > 0 else np.zeros_like(err2d))


def _panel(arr):
    """A uint8 array (H, W[, 3]) as an RGB image no wider than PANEL."""
    from PIL import Image

    img = Image.fromarray(arr).convert("RGB")
    if img.width > PANEL:
        img = img.resize((PANEL, max(1, round(img.height * PANEL / img.width))), Image.BILINEAR)
    return img


def _sheet(rows: list[tuple[str, list]], path: Path) -> str:
    """Rows of panels, each row with a label above it, as one PNG."""
    from PIL import Image, ImageDraw

    rows = [(label, [_panel(p) for p in panels]) for label, panels in rows if panels]
    if not rows:
        return ""
    gap, text = 4, 14
    width = max(sum(p.width for p in ps) + gap * (len(ps) - 1) for _, ps in rows)
    height = sum(max(p.height for p in ps) + text + gap for _, ps in rows)
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    y = 0
    for label, ps in rows:
        draw.text((2, y), label, fill=(0, 0, 0))
        y += text
        x = 0
        for p in ps:
            sheet.paste(p, (x, y))
            x += p.width + gap
        y += max(p.height for p in ps) + gap
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path.name


def _shift(a, b, max_frac: float = 0.25) -> tuple[int, ...]:
    """How far ``a`` sits from ``b``, by the peak of their cross-correlation (0 = aligned)."""
    a = a - a.mean()
    b = b - b.mean()
    if not a.any() or not b.any():
        return tuple(0 for _ in a.shape)
    corr = np.fft.ifftn(np.fft.fftn(a) * np.conj(np.fft.fftn(b))).real
    peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
    out = []
    for k, n in zip(peak, corr.shape, strict=True):
        s = int(k) if k <= n // 2 else int(k) - n
        out.append(s if abs(s) <= max(1, int(n * max_frac)) else 0)
    return tuple(out)


def _delay(a, b, max_lag: int) -> int:
    """Samples by which 1-D ``a`` lags ``b`` (positive: ``a`` is late), within max_lag."""
    n = min(len(a), len(b))
    if n < 2:
        return 0
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    if not a.any() or not b.any():
        return 0
    size = 1 << (2 * n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    vals = np.concatenate([corr[: max_lag + 1], corr[size - max_lag :]])
    return int(lags[int(np.argmax(vals))])


def _start(curve) -> int | None:
    """The first index (not 0) from which the error stays above 2x the quiet level."""
    c = np.asarray(curve, dtype=np.float64)
    if c.size < 4:
        return None
    low = float(np.percentile(c, 25))
    above = c > START_OVER_LOW * low if low > 0 else c > 0
    for i in range(1, c.size):
        if above[i] and not above[:i].any() and above[i:].mean() >= START_STAYS:
            return i
    return None


def _region_share(err2) -> float | None:
    """Share of the error energy in the top REGION_TOP of TILE x TILE tiles."""
    h, w = (err2.shape[0] // TILE) * TILE, (err2.shape[1] // TILE) * TILE
    if h == 0 or w == 0:
        return None
    tiles = err2[:h, :w].reshape(h // TILE, TILE, w // TILE, TILE).sum(axis=(1, 3)).ravel()
    if tiles.size < 10 or tiles.sum() <= 0:
        return None
    k = max(1, math.ceil(REGION_TOP * tiles.size))
    return float(np.sort(tiles)[-k:].sum() / tiles.sum())


def _offset(mean: float, std: float) -> float:
    return abs(mean) / std if std > 0 else 0.0


def _worst_apart(values, k: int = 3, worse_is_high: bool = True) -> list[int]:
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=worse_is_high)
    picked: list[int] = []
    for i in order:
        if all(abs(i - j) > 1 for j in picked):
            picked.append(i)
        if len(picked) == k:
            break
    return picked


def _psnr(mse: float, peak: float) -> float:
    return float("inf") if mse <= 0 else 10 * math.log10(peak * peak / mse)


def _frames(port: list[Path], ref: list[Path], into: Path, name: str) -> dict:
    """Frames or a picture: one cheap pass for the per-frame error, then the worst looked at."""
    out: dict = {"frames": {"port": len(port), "reference": len(ref)}}
    reasons = []
    n = min(len(port), len(ref))
    if len(port) != len(ref):
        reasons.append(f"frame count differs: port {len(port)}, reference {len(ref)}")
    mse, peak, sums, sq, count = [], 0.0, None, 0.0, 0
    for i in range(n):
        a, _ = _image(port[i])
        b, pb = _image(ref[i])
        if a.shape != b.shape:
            out["shape"] = {"frame": i, "port": list(a.shape), "reference": list(b.shape)}
            reasons.append(f"frame {i} shape differs: {a.shape} against {b.shape}")
            n = i
            break
        d = a - b
        mse.append(float((d**2).mean()))
        peak = max(peak, pb if pb is not None else float(np.abs(b).max()))
        s = d.reshape(-1, d.shape[-1]).sum(0)
        sums = s if sums is None else sums + s
        sq += float((d**2).sum())
        count += d.size
    if n == 0:
        out.update({"structured": bool(reasons), "structure": reasons})
        return out
    peak = peak or 1.0
    psnr = [_psnr(m, peak) for m in mse]
    channels = sums / (count / len(sums))
    mean = float(sums.sum() / count)
    std = math.sqrt(max(sq / count - mean * mean, 0.0))
    worst = _worst_apart(mse)
    out.update({
        "psnr": [_r(v, 2) for v in psnr], "worst_frame": worst[0], "worst_frames": worst,
        "worst_psnr": _r(psnr[worst[0]], 2), "peak": _r(peak),
        "mean_offset": _r(mean, 6), "channel_offset": [_r(c, 6) for c in channels],
        "offset_over_std": _r(_offset(mean, std)),
    })  # fmt: skip
    if _offset(mean, std) > OFFSET_OVER_STD:
        reasons.append(f"mean offset {mean:.4g} is {_offset(mean, std):.2f} of the error spread")
    for c, v in enumerate(channels):
        if std > 0 and abs(v) / std > OFFSET_OVER_STD and len(channels) > 1:
            reasons.append(f"channel {c} offset {v:.4g}")
    if n >= 2:
        x = np.arange(n, dtype=np.float64)
        med = float(np.median(mse)) or 1e-30
        out["trend"] = _r(float(np.polyfit(x, mse, 1)[0]) * (n - 1) / med)
        s = _start(mse)
        out["start_frame"] = s
        if s is not None:
            reasons.append(f"the error starts at frame {s} and stays")
    a, _ = _image(port[worst[0]])
    b, _ = _image(ref[worst[0]])
    shift = _shift(a.mean(-1), b.mean(-1))
    out["shift"] = list(shift)
    if any(shift):
        reasons.append(f"frame {worst[0]} is shifted by {shift} (rows, columns)")
    region = _region_share(((a - b) ** 2).sum(-1))
    out["region_share"] = _r(region)
    if region is not None and region > REGION_SHARE:
        reasons.append(f"{region:.0%} of the error is in {REGION_TOP:.0%} of the picture")
    rows = []
    for i in worst:
        a, _ = _image(port[i])
        b, _ = _image(ref[i])
        lo, hi = _range(b)
        rows.append((f"frame {i}: {psnr[i]:.2f} dB   port | reference | error",
                     [_to_uint8(a, lo, hi), _to_uint8(b, lo, hi),
                      _heat(np.abs(a - b).sum(-1))]))  # fmt: skip
    out["sheet"] = _sheet(rows, into / f"sheet-{name}.png")
    out.update({"structured": bool(reasons), "structure": reasons})
    return out


def _mask(port: list[Path], ref: list[Path], into: Path) -> dict:
    out: dict = {"frames": {"port": len(port), "reference": len(ref)}}
    reasons = []
    if len(port) != len(ref):
        reasons.append(f"frame count differs: port {len(port)}, reference {len(ref)}")
    per, ious, inner, edge = [], [], [], []
    n = min(len(port), len(ref))
    for i in range(n):
        a, pa = _image(port[i], gray=True)
        b, pb = _image(ref[i], gray=True)
        if a.shape != b.shape:
            reasons.append(f"frame {i} shape differs: {a.shape} against {b.shape}")
            n = i
            break
        a, b = a[..., 0] / (pa or 1.0), b[..., 0] / (pb or 1.0)
        ma, mb = a > 0.5, b > 0.5
        union = (ma | mb).sum()
        ious.append(float((ma & mb).sum() / union) if union else 1.0)
        xor = ma ^ mb
        per.append(float(xor.mean()))
        pad = np.pad(mb, 1, mode="edge")
        nb = [pad[1 + dy: pad.shape[0] - 1 + dy, 1 + dx: pad.shape[1] - 1 + dx]
              for dy in (-1, 0, 1) for dx in (-1, 0, 1)]  # fmt: skip
        border = np.logical_or.reduce(nb) & ~np.logical_and.reduce(nb)
        edge.append(float(xor[border].mean()) if border.any() else 0.0)
        inner.append(float(xor[~border].mean()) if (~border).any() else 0.0)
    if n == 0:
        out.update({"structured": bool(reasons), "structure": reasons})
        return out
    worst = int(np.argmax(per))
    out.update({"iou": [_r(v) for v in ious], "differing": [_r(v, 6) for v in per],
                "edge_differing": _r(max(edge), 6), "interior_differing": _r(max(inner), 6),
                "worst_frame": worst})  # fmt: skip
    if max(inner) > MASK_INTERIOR:
        reasons.append(f"{max(inner):.2%} of the mask's interior differs, not only its edges")
    s = _start(per)
    if s is not None:
        reasons.append(f"the masks part from frame {s} on")
    a, pa = _image(port[worst], gray=True)
    b, pb = _image(ref[worst], gray=True)
    a, b = a[..., 0] / (pa or 1.0), b[..., 0] / (pb or 1.0)
    xor = ((a > 0.5) ^ (b > 0.5)).astype(np.float64)
    out["sheet"] = _sheet([(f"frame {worst}: IoU {ious[worst]:.4f}   port | reference | XOR",
                            [_to_uint8(a, 0, 1), _to_uint8(b, 0, 1), _heat(xor)])],
                          into / "sheet-mask.png")  # fmt: skip
    out.update({"structured": bool(reasons), "structure": reasons})
    return out


def _spectrogram(x, n_fft: int, hop: int):
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    return np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft), axis=-1))  # (frames, bins)


def _audio(port: Path, ref: Path, into: Path) -> dict:
    a, ra = quality._wav_samples(port)
    b, rb = quality._wav_samples(ref)
    out: dict = {
        "rate": {"port": ra, "reference": rb},
        "seconds": {"port": _r(a.shape[1] / ra, 3), "reference": _r(b.shape[1] / rb, 3)},
    }
    reasons = []
    if ra != rb:
        reasons.append(f"rate differs: {ra} against {rb} Hz")
        out.update({"structured": True, "structure": reasons})
        return out
    if a.shape[1] != b.shape[1]:
        reasons.append(f"length differs: {a.shape[1]} against {b.shape[1]} samples")
    x, y = a.mean(0), b.mean(0)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    delay = _delay(x, y, min(n - 1, int(MAX_DELAY_S * ra)))
    out["delay_samples"] = delay
    out["delay_ms"] = _r(1000 * delay / ra, 2)
    if delay:
        reasons.append(f"the port is {1000 * delay / ra:+.2f} ms off the reference")

    def rms_db(v):
        r = math.sqrt(float((v**2).mean())) if v.size else 0.0
        return 20 * math.log10(r) if r > 0 else -120.0

    loud = rms_db(x) - rms_db(y)
    out["loudness_offset_db"] = _r(loud, 2)
    if abs(loud) > LOUDNESS_DB:
        reasons.append(f"the port is {loud:+.2f} dB louder than the reference")
    w = max(1, int(AUDIO_WINDOW_S * ra))
    k = n // w
    if k:
        d = (x[: k * w] - y[: k * w]).reshape(k, w)
        ref_rms = np.sqrt((y[: k * w].reshape(k, w) ** 2).mean(1))
        err = np.sqrt((d**2).mean(1))
        rel = err / np.maximum(ref_rms, 1e-3)
        worst = int(np.argmax(err))
        out.update(
            {
                "window_s": AUDIO_WINDOW_S,
                "worst_window": worst,
                "worst_window_s": _r(worst * w / ra, 3),
                "window_error_db": [_r(20 * math.log10(max(e, 1e-12)), 1) for e in err],
            }
        )
        s = _start(rel)
        out["start_s"] = None if s is None else _r(s * w / ra, 3)
        if s is not None:
            reasons.append(f"the error starts at {s * w / ra:.2f} s and stays")
    else:
        worst = 0
    n_fft = max(256, 1 << round(math.log2(ra * 0.04)))
    hop = n_fft // 4
    sa, sb = _spectrogram(x, n_fft, hop), _spectrogram(y, n_fft, hop)
    freqs = np.fft.rfftfreq(n_fft, 1 / ra)
    edges = np.geomspace(20.0, ra / 2, BANDS + 1)
    rel_band = []
    for lo, hi in itertools.pairwise(edges):
        m = (freqs >= lo) & (freqs < hi)
        ref_e = float((sb[:, m] ** 2).sum()) if m.any() else 0.0
        err_e = float(((sa[:, m] - sb[:, m]) ** 2).sum()) if m.any() else 0.0
        rel_band.append(err_e / ref_e if ref_e > 0 else 0.0)
    total = sum(rel_band)
    share = [v / total if total > 0 else 0.0 for v in rel_band]
    out["bands_hz"] = [[_r(lo, 0), _r(hi, 0)] for lo, hi in itertools.pairwise(edges)]
    out["band_share"] = [_r(v) for v in share]
    if share and max(share) > BAND_SHARE:
        j = int(np.argmax(share))
        reasons.append(f"{max(share):.0%} of the relative error is in "
                       f"{edges[j]:.0f}-{edges[j + 1]:.0f} Hz")  # fmt: skip
    # The sheet: one second around the worst window, both spectrograms and their difference.
    c = worst * w
    lo, hi = max(0, c - ra // 2), min(n, c + ra // 2)
    ta = np.log10(_spectrogram(x[lo:hi], n_fft, hop).T[::-1] + 1e-9)
    tb = np.log10(_spectrogram(y[lo:hi], n_fft, hop).T[::-1] + 1e-9)
    vmin, vmax = float(tb.min()), float(tb.max())
    norm = lambda s: _colormap((s - vmin) / max(vmax - vmin, 1e-9))  # noqa: E731
    out["sheet"] = _sheet([(f"{lo / ra:.2f}-{hi / ra:.2f} s   port | reference | difference",
                            [norm(ta), norm(tb), _heat(np.abs(ta - tb))])],
                          into / "sheet-audio.png")  # fmt: skip
    out.update({"structured": bool(reasons), "structure": reasons})
    return out


def _text(port: Path, ref: Path) -> dict:
    a = port.read_text(errors="replace").split()
    b = ref.read_text(errors="replace").split()
    first = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
    if first is None and len(a) != len(b):
        first = min(len(a), len(b))
    out: dict = {"tokens": {"port": len(a), "reference": len(b)}, "first_difference": first,
                 "share_matching": _r(difflib.SequenceMatcher(None, a, b,
                                                              autojunk=False).ratio())}  # fmt: skip
    if first is not None:
        out["at"] = {
            "port": " ".join(a[first : first + 8]),
            "reference": " ".join(b[first : first + 8]),
        }
    if len(a) * len(b) <= 25_000_000:
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            cur = [i]
            for j, y in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
            prev = cur
        out["edit_distance"] = prev[-1]
    else:
        out["edit_distance"] = None
    reasons = [] if first is None else [f"the text differs from token {first} on"]
    out.update({"structured": bool(reasons), "structure": reasons})
    return out


def _as_2d(a):
    a = np.asarray(a, dtype=np.float64)
    while a.ndim > 2 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 1:
        return a[:, None]
    return a.reshape(-1, a.shape[-1])


def _actions(port: Path, ref: Path, into: Path) -> dict:
    a, b = _as_2d(np.load(port)), _as_2d(np.load(ref))
    if a.shape != b.shape:
        reasons = [f"shape differs: {list(a.shape)} against {list(b.shape)}"]
        return {"shape": {"port": list(a.shape), "reference": list(b.shape)},
                "structured": True, "structure": reasons}  # fmt: skip
    d = a - b
    scale = np.maximum(np.abs(b).max(0), 1e-12)
    per_dim = np.sqrt((d**2).mean(0)) / scale
    over_t = np.sqrt((d**2).mean(1))
    mean, std = d.mean(0), d.std(0)
    delays = [_delay(a[:, k], b[:, k], max(0, len(a) // 4)) for k in range(a.shape[1])]
    reasons = []
    for k in range(a.shape[1]):
        if _offset(mean[k], std[k]) > OFFSET_OVER_STD and abs(mean[k]) > 1e-9 * scale[k]:
            reasons.append(f"dimension {k} offset {mean[k]:.4g}")
        if delays[k]:
            reasons.append(f"dimension {k} is {delays[k]:+d} steps off the reference")
    s = _start(over_t**2)
    if s is not None:
        reasons.append(f"the error starts at step {s} and stays")
    out = {"steps": int(a.shape[0]), "dims": int(a.shape[1]),
           "per_dim_rel": [_r(v) for v in per_dim], "over_time": [_r(v, 6) for v in over_t],
           "offset": [_r(v, 6) for v in mean], "delay_steps": delays, "start_step": s,
           "trend": _r(float(np.polyfit(np.arange(len(over_t)), over_t, 1)[0]) * len(over_t)
                       / (float(np.median(over_t)) or 1e-30)) if len(over_t) > 1 else None}  # fmt: skip
    out["sheet"] = _plot(a, b, into / "sheet-actions.png")
    out.update({"structured": bool(reasons), "structure": reasons})
    return out


def _plot(a, b, path: Path) -> str:
    """Each dimension a small line plot: the port in red, the reference in blue."""
    from PIL import Image, ImageDraw

    rows = []
    for k in range(min(a.shape[1], 8)):
        w, h = PANEL, 80
        img = Image.new("RGB", (w, h), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        lo = float(min(a[:, k].min(), b[:, k].min()))
        hi = float(max(a[:, k].max(), b[:, k].max()))
        span = hi - lo or 1.0
        for series, colour in ((b[:, k], (40, 90, 220)), (a[:, k], (220, 40, 40))):
            pts = [(i * (w - 1) / max(len(series) - 1, 1), (h - 1) * (1 - (v - lo) / span))
                   for i, v in enumerate(series)]  # fmt: skip
            if len(pts) > 1:
                draw.line(pts, fill=colour, width=1)
        rows.append((f"dimension {k}: port red, reference blue", [np.asarray(img)]))
    return _sheet(rows, path)


def _pool(m, size: int):
    """Block-mean m (2-D) down to at most size x size."""
    fy, fx = max(1, math.ceil(m.shape[0] / size)), max(1, math.ceil(m.shape[1] / size))
    h, w = (m.shape[0] // fy) * fy, (m.shape[1] // fx) * fx
    if h == 0 or w == 0:
        return m
    return m[:h, :w].reshape(h // fy, fy, w // fx, fx).mean(axis=(1, 3))


def _tensor(port: Path, ref: Path, into: Path, name: str) -> dict:
    a = np.asarray(np.load(port), dtype=np.float64)
    b = np.asarray(np.load(ref), dtype=np.float64)
    if a.shape != b.shape:
        reasons = [f"shape differs: {list(a.shape)} against {list(b.shape)}"]
        return {"shape": {"port": list(a.shape), "reference": list(b.shape)},
                "structured": True, "structure": reasons}  # fmt: skip
    d2 = (a - b) ** 2
    out: dict = {"shape": list(a.shape)}
    reasons = []
    if not np.isfinite(a).all():
        reasons.append("the port holds NaN or Inf")
    if a.ndim == 5:  # (batch, channels, latent frames, height, width)
        rows = d2.sum(axis=(0, 1, 3, 4))
        out["per_frame"] = [_r(v, 6) for v in np.sqrt(d2.mean(axis=(0, 1, 3, 4)))]
        out["per_channel"] = [_r(v, 6) for v in np.sqrt(d2.mean(axis=(0, 2, 3, 4)))]
        heat = d2.mean(axis=(0, 3, 4)).T  # frames x channels
        axis = "latent frame"
    elif a.ndim == 4:  # (batch, channels, height, width)
        rows = d2.sum(axis=(0, 1, 3))
        out["per_channel"] = [_r(v, 6) for v in np.sqrt(d2.mean(axis=(0, 2, 3)))]
        heat = d2.mean(axis=(0, 1))  # height x width
        axis = "row"
    else:  # (batch,) tokens, channels
        m = _as_2d(d2)
        rows = m.sum(1)
        out["per_channel"] = [_r(v, 6) for v in np.sqrt(m.mean(0))[:4096]]
        heat = m  # tokens x channels
        axis = "row"
    out["per_row"] = [_r(v, 6) for v in np.sqrt(rows)[:4096]]
    total = float(rows.sum())
    if rows.size >= MIN_ROWS and total > 0:
        order = np.sort(rows)[::-1]
        need = int(np.searchsorted(np.cumsum(order), ROWS_ENERGY * total) + 1)
        out["rows_for_80pct"] = need
        if need / rows.size < ROWS_SHARE:
            reasons.append(f"80% of the error is in {need} of {rows.size} {axis}s")
    diff = a - b
    off = _offset(float(diff.mean()), float(diff.std()))
    out["offset_over_std"] = _r(off)
    if off > OFFSET_OVER_STD:
        reasons.append(f"mean offset {float(diff.mean()):.4g}")
    out["sheet"] = _sheet([(f"{name}: squared error, {axis}s down, channels across"
                            if heat.ndim == 2 else name,
                            [_heat(_pool(np.atleast_2d(heat), HEATMAP))])],
                          into / f"sheet-{name}.png")  # fmt: skip
    out.update({"structured": bool(reasons), "structure": reasons})
    return out


def _one(name: str, port: list[Path], ref: list[Path], into: Path) -> dict:
    if name == "image":
        return _frames(port, ref, into, name)
    if name == "mask":
        return _mask(port, ref, into)
    if name == "audio":
        return _audio(port[0], ref[0], into)
    if name == "text":
        return _text(port[0], ref[0])
    if name == "actions":
        return _actions(port[0], ref[0], into)
    return _tensor(port[0], ref[0], into, name)


def inspect(port: list[Path], reference: list[Path], into: Path,
            stages: list[dict] | None = None) -> dict:  # fmt: skip
    """Every output the two arms saved, compared where it differs; writes ``into``.

    ``port`` and ``reference`` are the arms' output folders, repeats after the first; the
    first of each is compared. ``stages`` (the check's per-stage records) is copied beside
    the findings so each output reads with its verdict.
    """
    port, reference = [Path(p) for p in port], [Path(p) for p in reference]
    into = Path(into)
    into.mkdir(parents=True, exist_ok=True)
    summary: dict = {"port": [str(p) for p in port], "reference": [str(p) for p in reference],
                     "repeats": {"port": len(port), "reference": len(reference)},
                     "outputs": {}}  # fmt: skip
    if stages:
        summary["check"] = [{"stage": s.get("stage"), "verdict": s.get("verdict"),
                             "worst": s.get("ab_worst"), "metric": s.get("metric")}
                            for s in stages if s.get("verdict") != "absent"]  # fmt: skip
    if not port or not reference:
        summary["structured"] = False
        (into / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        return summary
    for name, patterns in OUTPUTS:
        a, b = _sequence(port[0], patterns), _sequence(reference[0], patterns)
        if a is None and b is None:
            continue
        if a is None or b is None:
            side = "port" if a is None else "reference"
            summary["outputs"][name] = {"missing_in": side, "structured": True,
                                        "structure": [f"only the {'reference' if a is None else 'port'} "
                                                      f"saved {name}"]}  # fmt: skip
            continue
        try:
            summary["outputs"][name] = _one(name, a, b, into)
        except Exception as exc:  # an artifact this tool cannot read: the agent looks itself
            summary["outputs"][name] = {"uninspected": f"{type(exc).__name__}: {exc}"[:300]}
    summary["structured"] = any(o.get("structured") for o in summary["outputs"].values())
    (into / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    _readme(summary, into)
    return summary


def structured(summary: dict) -> list[str]:
    """Every reason any output's difference has a shape, as '<output>: <reason>'."""
    return [f"{name}: {r}" for name, o in (summary.get("outputs") or {}).items()
            for r in o.get("structure") or []]  # fmt: skip


def _readme(summary: dict, into: Path) -> None:
    lines = ["# What inspect/ holds", "",
             "Measured from the arms' saved outputs: the first port run against the first "
             "reference run. A pattern points to a cause; it proves none.", "",
             "| output | summary.json holds | sheet |", "|---|---|---|"]  # fmt: skip
    for name, o in summary["outputs"].items():
        if "uninspected" in o:
            what = f"NOT INSPECTED ({o['uninspected']}): look at it yourself"
        elif "missing_in" in o:
            what = f"missing in the {o['missing_in']}"
        else:
            what = _README.get(name, "")
        lines.append(f"| {name} | {what} | {o.get('sheet') or '-'} |")
    lines += ["", "`structured` is true for an output whose difference has a shape; "
              "`structure` says which. An even noise with no shape reads false."]  # fmt: skip
    (into / "README.md").write_text("\n".join(lines) + "\n")


def line(name: str, o: dict) -> str:
    if "uninspected" in o:
        return f"{name}: not inspected -- {o['uninspected']}"
    if "missing_in" in o:
        return f"{name}: missing in the {o['missing_in']}"
    return f"{name}: " + ("; ".join(o["structure"]) if o.get("structured") else "no structure")


def run(args: argparse.Namespace) -> int:
    stages = None
    if getattr(args, "check", None):
        rec = json.loads(Path(args.check).read_text())
        stages = ((rec.get("official") or {}).get("quality") or rec.get("quality") or {}).get(
            "stages"
        )
    got = inspect(args.port, args.reference, Path(args.out), stages)
    for name, o in got["outputs"].items():
        print(f"patch inspect: {line(name, o)}")
    if not got["outputs"]:
        print("patch inspect: no output both arms could be compared on")
    print(f"patch inspect: -> {Path(args.out) / 'summary.json'}")
    return 0
