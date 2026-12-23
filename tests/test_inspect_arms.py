"""patch inspect: where two arms' outputs differ, and whether the difference has a shape."""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

from x_forge.frontend import inspect_arms

RNG = np.random.default_rng(0)


def _arms(tmp_path: Path) -> tuple[Path, Path]:
    port, ref = tmp_path / "port", tmp_path / "ref"
    port.mkdir()
    ref.mkdir()
    return port, ref


def _video(d: Path, frames) -> None:
    (d / "frames").mkdir(exist_ok=True)
    for i, f in enumerate(frames):
        np.save(d / "frames" / f"f{i:04d}.npy", f.astype(np.float32))


def _clip(n: int = 6, h: int = 64, w: int = 96):
    return [RNG.random((h, w, 3)) for _ in range(n)]


def _noisy(frames, sigma: float = 1e-3):
    return [f + RNG.normal(0, sigma, f.shape) for f in frames]


def _image(tmp_path, port_frames, ref_frames) -> dict:
    port, ref = _arms(tmp_path)
    _video(port, port_frames)
    _video(ref, ref_frames)
    got = inspect_arms.inspect([port], [ref], tmp_path / "inspect")
    return got["outputs"]["image"]


def test_an_even_noise_has_no_structure(tmp_path):
    ref = _clip()
    o = _image(tmp_path, _noisy(ref), ref)
    assert o["structured"] is False, o["structure"]
    assert o["shift"] == [0, 0] and len(o["psnr"]) == 6
    assert (tmp_path / "inspect" / "sheet-image.png").is_file()
    s = json.loads((tmp_path / "inspect" / "summary.json").read_text())
    assert s["structured"] is False and s["repeats"] == {"port": 1, "reference": 1}
    assert "image" in (tmp_path / "inspect" / "README.md").read_text()


def test_a_shifted_frame_is_found(tmp_path):
    ref = _clip()
    port = [f.copy() for f in ref]
    port[3] = np.roll(ref[3], (2, -3), axis=(0, 1))
    o = _image(tmp_path, port, ref)
    assert o["worst_frame"] == 3 and o["shift"] == [2, -3]
    assert o["structured"] and any("shifted" in r for r in o["structure"])


def test_an_offset_is_found(tmp_path):
    ref = _clip()
    o = _image(tmp_path, [f + 0.02 for f in _noisy(ref)], ref)
    assert o["structured"] and any("offset" in r for r in o["structure"])


def test_an_error_in_one_region_is_found(tmp_path):
    ref = _clip()
    port = _noisy(ref, 1e-4)
    for f in port:
        f[:16, :16] += RNG.normal(0, 0.05, (16, 16, 3))
    o = _image(tmp_path, port, ref)
    assert o["region_share"] > 0.5
    assert any("of the error is in" in r for r in o["structure"])


def test_a_gap_that_starts_at_a_later_frame_is_found(tmp_path):
    ref = _clip(8)
    port = _noisy(ref, 1e-4)
    for f in port[4:]:
        f += RNG.normal(0, 0.01, f.shape)
    o = _image(tmp_path, port, ref)
    assert o["start_frame"] == 4 and any("starts at frame 4" in r for r in o["structure"])


def _wav(p: Path, x, rate: int = 16000) -> None:
    with wave.open(str(p), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def test_a_delayed_sound_is_found(tmp_path):
    port, ref = _arms(tmp_path)
    x = RNG.normal(0, 0.2, 16000)
    _wav(ref / "output.wav", x)
    _wav(port / "output.wav", np.concatenate([np.zeros(80), x[:-80]]))
    o = inspect_arms.inspect([port], [ref], tmp_path / "i")["outputs"]["audio"]
    assert o["delay_samples"] == 80 and o["delay_ms"] == 5.0
    assert o["structured"] and (tmp_path / "i" / "sheet-audio.png").is_file()


def test_the_same_sound_has_no_structure(tmp_path):
    port, ref = _arms(tmp_path)
    x = RNG.normal(0, 0.2, 16000)
    _wav(ref / "output.wav", x)
    _wav(port / "output.wav", x + RNG.normal(0, 1e-4, x.shape))
    o = inspect_arms.inspect([port], [ref], tmp_path / "i")["outputs"]["audio"]
    assert o["delay_samples"] == 0 and o["structured"] is False, o["structure"]


def test_masks_xor_and_interior(tmp_path):
    port, ref = _arms(tmp_path)
    (port / "mask").mkdir()
    (ref / "mask").mkdir()
    m = np.zeros((64, 64))
    m[16:48, 16:48] = 1
    np.save(ref / "mask" / "m0.npy", m)
    p = m.copy()
    p[20:30, 20:30] = 0  # a hole inside, not an edge
    np.save(port / "mask" / "m0.npy", p)
    o = inspect_arms.inspect([port], [ref], tmp_path / "i")["outputs"]["mask"]
    assert o["iou"][0] < 1 and o["interior_differing"] > 0.01
    assert o["structured"] and (tmp_path / "i" / "sheet-mask.png").is_file()


def test_text_first_difference(tmp_path):
    port, ref = _arms(tmp_path)
    (ref / "output.txt").write_text("a cat sits on the mat")
    (port / "output.txt").write_text("a cat sat on the mat")
    o = inspect_arms.inspect([port], [ref], tmp_path / "i")["outputs"]["text"]
    assert o["first_difference"] == 2 and o["edit_distance"] == 1
    assert o["at"]["port"].startswith("sat")


def test_actions_delay_and_plot(tmp_path):
    port, ref = _arms(tmp_path)
    t = np.linspace(0, 6, 64)
    a = np.stack([np.sin(t), np.cos(2 * t)], 1)
    np.save(ref / "actions.npy", a)
    np.save(port / "actions.npy", np.roll(a, 3, axis=0))
    o = inspect_arms.inspect([port], [ref], tmp_path / "i")["outputs"]["actions"]
    assert 3 in o["delay_steps"] and o["structured"]
    assert (tmp_path / "i" / "sheet-actions.png").is_file()


def test_a_tensor_whose_error_is_in_some_rows_only(tmp_path):
    port, ref = _arms(tmp_path)
    e = RNG.normal(0, 1, (1, 100, 32))
    p = e + RNG.normal(0, 1e-6, e.shape)
    p[0, 90:] += RNG.normal(0, 0.1, (10, 32))  # padding rows
    np.save(ref / "prompt_embeds.npy", e)
    np.save(port / "prompt_embeds.npy", p)
    o = inspect_arms.inspect([port], [ref], tmp_path / "i")["outputs"]["prompt_embeds"]
    assert o["rows_for_80pct"] <= 10 and o["structured"]
    assert (tmp_path / "i" / "sheet-prompt_embeds.png").is_file()


def test_a_5d_latent_reports_per_frame(tmp_path):
    port, ref = _arms(tmp_path)
    lat = RNG.normal(0, 1, (1, 4, 6, 8, 8))
    np.save(ref / "latent_final.npy", lat)
    np.save(port / "latent_final.npy", lat + RNG.normal(0, 1e-3, lat.shape))
    o = inspect_arms.inspect([port], [ref], tmp_path / "i")["outputs"]["latent_final"]
    assert len(o["per_frame"]) == 6 and len(o["per_channel"]) == 4
    assert o["structured"] is False, o["structure"]


def test_an_output_in_one_arm_only_is_missing(tmp_path):
    port, ref = _arms(tmp_path)
    _video(ref, _clip(2))
    _video(port, _clip(2))
    (ref / "output.txt").write_text("hello")
    got = inspect_arms.inspect([port], [ref], tmp_path / "i")
    assert got["outputs"]["text"]["missing_in"] == "port"
    assert any(r.startswith("text: ") for r in inspect_arms.structured(got))


def test_an_artifact_it_cannot_read_is_marked_uninspected(tmp_path):
    port, ref = _arms(tmp_path)
    (ref / "actions.npy").write_bytes(b"not numpy")
    (port / "actions.npy").write_bytes(b"not numpy")
    got = inspect_arms.inspect([port], [ref], tmp_path / "i")
    assert "uninspected" in got["outputs"]["actions"]
    assert "NOT INSPECTED" in (tmp_path / "i" / "README.md").read_text()


def test_the_cli(tmp_path):
    port, ref = _arms(tmp_path)
    ref_frames = _clip(3)
    _video(ref, ref_frames)
    _video(port, _noisy(ref_frames))
    out = subprocess.run([sys.executable, "-m", "x_forge.skills", "patch", "inspect",
                          "--port", str(port), "--reference", str(ref), "-o",
                          str(tmp_path / "i")], capture_output=True, text=True)  # fmt: skip
    assert out.returncode == 0, out.stderr
    assert "patch inspect: image: no structure" in out.stdout
    assert (tmp_path / "i" / "summary.json").is_file()
