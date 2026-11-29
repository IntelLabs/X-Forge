"""The host timer over independently prepared copies: each call finds its data out of cache
while the threads that run it stay busy, where a flush between calls would let them sleep."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from x_forge.core import executor as ex_mod
from x_forge.core import topology


class Copy:
    """A prepared call that logs what is done to it."""

    def __init__(self, log, i):
        self.log, self.i = log, i

    def reset(self):
        self.log.append(("reset", self.i))

    def forward(self, *args):
        self.log.append(("forward", self.i))

    def __call__(self, *args):
        self.reset()
        self.forward(*args)


def _host(monkeypatch, llc=1000, grow=600, fail_at=None, readable=True):
    """An executor on the host whose memory grows by ``grow`` bytes per prepared copy."""
    resident = {"bytes": 10_000}
    monkeypatch.setattr(topology, "placement", lambda: {"llc_bytes": llc})
    monkeypatch.setattr(topology, "resident_bytes",
                        lambda: resident["bytes"] if readable else None)  # fmt: skip
    log, made = [], []

    def make():
        if fail_at is not None and len(made) + 1 == fail_at:
            raise MemoryError("no memory left")
        made.append(Copy(log, len(made)))
        resident["bytes"] += grow
        return made[-1]

    ex = ex_mod.KernelBenchExecutor(device="cpu", benchmark_iters=20, warmup_iters=1, rounds=2)
    return ex, make, made, log


def test_copies_are_added_until_the_others_hold_twice_the_cache(monkeypatch):
    ex, make, made, _ = _host(monkeypatch)
    (rot,) = ex.host_rotations([make])
    # the copies after the first: 4 x 600 = 2400 >= 2 x 1000
    assert isinstance(rot, ex_mod.Rotation) and len(rot.copies) == 5 == len(made)
    assert "copies (5)" in ex.flush_note and "2400 resident bytes" in ex.flush_note
    assert "no cache flush ran" in ex.flush_note


def test_a_rotation_times_each_copy_in_turn_restored_after_and_no_flush(monkeypatch):
    ex, make, _, log = _host(monkeypatch)
    (rot,) = ex.host_rotations([make])
    log.clear()
    ex._host_samples(rot, (), 7)
    assert [e for e in log if e[0] == "forward"] == [("forward", i % 5) for i in range(7)]
    assert log[:2] == [("forward", 0), ("reset", 0)]
    ex._host_samples(rot, (), 1)
    assert log[-2] == ("forward", 2)  # the turn carries on across calls
    assert not hasattr(ex, "_host_flush")


@pytest.mark.parametrize("case, why", [
    ({"readable": False}, "resident memory could not be read"),
    ({"grow": 0}, "one per timed sample"),
    ({"fail_at": 3}, "preparing copy 3 failed (MemoryError"),
])  # fmt: skip
def test_a_rotation_that_cannot_be_made_falls_back_to_the_flush(monkeypatch, case, why):
    ex, make, _, _ = _host(monkeypatch, **case)
    (call,) = ex.host_rotations([make])
    assert not isinstance(call, ex_mod.Rotation)
    ex._host_samples(call, (), 1)
    assert "read flush ran" in ex.flush_note and why in ex.flush_note


def test_both_arms_are_timed_the_same_way(monkeypatch):
    """Arm B prepares once but no second copy: neither arm rotates, so neither alone pays
    for the flush its threads sleep through."""
    ex, make, _, _ = _host(monkeypatch)
    b_made = []

    def make_b():
        if b_made:
            raise MemoryError("none")
        b_made.append(Copy([], -1))
        return b_made[-1]

    calls = ex.host_rotations([make, make_b])
    assert not any(isinstance(c, ex_mod.Rotation) for c in calls)
    ex._host_samples(calls[0], (), 1)
    assert "preparing copy 2 failed" in ex.flush_note


def test_off_the_host_each_arm_is_one_call(monkeypatch):
    monkeypatch.setattr(topology, "placement", lambda: pytest.fail("read on a device"))
    ex = ex_mod.KernelBenchExecutor(device="cpu")
    ex.device = "xpu"
    made = []
    calls = ex.host_rotations([lambda: made.append(1) or "a", lambda: made.append(2) or "b"])
    assert calls == ["a", "b"] and made == [1, 2]


def test_interleaved_rounds_run_over_rotations(monkeypatch):
    ex, make, _, _ = _host(monkeypatch)
    a, b = ex.host_rotations([make, make])
    *_, ratios = ex.time_interleaved(a, (), b, ())
    assert len(ratios) == ex.rounds and all(r > 0 for r in ratios)


def test_resident_bytes_reads_statm(tmp_path):
    statm = tmp_path / "proc" / "self"
    statm.mkdir(parents=True)
    (statm / "statm").write_text("5000 1234 300 1 0 900 0\n")
    import os

    assert topology.resident_bytes(tmp_path) == 1234 * os.sysconf("SC_PAGE_SIZE")
    assert topology.resident_bytes(tmp_path / "none") is None


def test_the_standalone_harness_rotates_each_builds_own_copies(monkeypatch):
    from x_forge.frontend import standalone

    monkeypatch.setattr(topology, "placement", lambda: {"llc_bytes": 1000})
    resident = {"bytes": 0}
    monkeypatch.setattr(topology, "resident_bytes", lambda: resident["bytes"])
    monkeypatch.setenv("X_FORGE_DEVICE", "cpu")
    for name, value in (("WARMUP", "1"), ("ITERS", "4"), ("ROUNDS", "2")):
        monkeypatch.setenv(f"X_FORGE_KERNEL_{name}", value)
    prepared = {"a": 0, "b": 0}

    def module(name):
        def prepare(kernel, dims, dtype, threads=0):
            prepared[name] += 1
            resident["bytes"] += 700
            return SimpleNamespace(forward=lambda: None)

        return SimpleNamespace(prepare=prepare)

    shapes = [{"variant": "v", "dims": {}, "dtype": "float32"}]
    got = standalone._time([module("a"), module("b")], "k", shapes, 4)
    (shape,) = got["shapes"]
    assert prepared == {"a": 4, "b": 4} and shape["copies"] == [4, 4]
    assert "copies (4, 4)" in shape["flush_note"] and shape["flush_note"] in got["flush_note"]


def test_the_in_model_timing_refuses_two_slot_orders_timed_differently(tmp_path, monkeypatch):
    from x_forge.frontend import inmodel

    def standalone(facts, mode, builds, kernel, shapes, where, *wrap, **extra):
        rotated = where.name == "time-AB"
        shape = {"variant": "v", "first_us": 1.0, "second_us": 1.0, "ratios": [1.0],
                 "copies": [3, 3] if rotated else [], "flush_note": "x"}  # fmt: skip
        return {"shapes": [shape]}, ""

    monkeypatch.setattr(inmodel, "_standalone", standalone)
    with pytest.raises(RuntimeError, match="rotated copies in one slot order"):
        inmodel._timed({}, {"A": "a", "B": "b"}, "k", [], tmp_path)
    assert inmodel.TIMING_METHOD != "standalone"


def test_an_external_baseline_without_a_floor_says_so_on_the_refusal(tmp_path, monkeypatch,
                                                                     capsys):  # fmt: skip
    import x_forge.external as external
    from x_forge.skills import benchmark

    spec = tmp_path / "s.yaml"
    spec.write_text(json.dumps({"captured_us": {"v": 2.0}, "v": [{"dims": {"N": 1}}]}))
    monkeypatch.setattr(external, "run_external",
                        lambda template, **kw: external.ExternalResult(
                            correctness=True, speedup=1.0, baseline_us=9.0, trial_us=9.0))  # fmt: skip
    args = SimpleNamespace(spec=str(spec), variant="v", baseline="b", optimized=str(tmp_path / "t"),
                           device="cpu", dsl="cpp", baseline_us=None)  # fmt: skip
    assert benchmark._one_shape(args, lambda: benchmark._run_external(args, "x {trial}")) == 1
    text = capsys.readouterr().out
    assert "BASELINE_NOT_CAPTURED_KERNEL" in text
    assert "reported its times without a timer floor" in text
    args.spec = str(spec)
    spec.write_text(json.dumps({"captured_us": {"v": 8.0}, "v": [{"dims": {"N": 1}}]}))
    assert benchmark._one_shape(args, lambda: benchmark._run_external(args, "x {trial}")) == 0
    assert "Timer floor" not in capsys.readouterr().out


def test_the_arms_are_prepared_a_copy_each_in_turn(monkeypatch):
    """No arm's copies are all older than another's: the order they were made in shows up in
    how they time."""
    ex, make, _, _ = _host(monkeypatch)
    order = []

    def arm(name):
        def made():
            order.append(name)
            return make()

        return made

    a, b = ex.host_rotations([arm("a"), arm("b")])
    assert order[:2] == ["a", "b"] and order[2:] == ["a", "b"] * 4
    assert len(a.copies) == len(b.copies) == 5


def test_a_reused_executor_does_not_keep_an_earlier_rotations_note(monkeypatch):
    ex, make, _, _ = _host(monkeypatch)
    ex.host_rotations([make])
    monkeypatch.setattr(topology, "resident_bytes", lambda: None)
    (call,) = ex.host_rotations([make])
    ex._host_samples(call, (), 1)
    assert "read flush ran" in ex.flush_note and "could not be read" in ex.flush_note
