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


def _host(monkeypatch, llc=1000, grow=600, fail_at=None, readable=True, scratch=0,
          trims=True, iters=20):  # fmt: skip
    """An executor on the host whose memory grows by ``grow`` bytes per prepared copy, plus
    ``scratch`` bytes it frees but stay resident until handed back (when ``trims``)."""
    resident = {"bytes": 10_000, "freed": 0}
    monkeypatch.setattr(topology, "placement", lambda: {"llc_bytes": llc})
    monkeypatch.setattr(topology, "resident_bytes",
                        lambda: resident["bytes"] if readable else None)  # fmt: skip

    def release():
        if trims:
            resident["bytes"] -= resident["freed"]
            resident["freed"] = 0
        return trims

    monkeypatch.setattr(topology, "release_freed", release)
    log, made = [], []

    def make():
        if fail_at is not None and len(made) + 1 == fail_at:
            raise MemoryError("no memory left")
        made.append(Copy(log, len(made)))
        resident["bytes"] += grow + scratch
        resident["freed"] += scratch
        return made[-1]

    ex = ex_mod.KernelBenchExecutor(device="cpu", benchmark_iters=iters, warmup_iters=1, rounds=2)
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


def test_with_no_timed_samples_copies_stop_at_one_instead_of_looping(monkeypatch):
    ex, make, made, _ = _host(monkeypatch, grow=0, iters=0)
    (call,) = ex.host_rotations([make])
    # one sample per round is still timed: as many copies as rounds, then the flush
    assert not isinstance(call, ex_mod.Rotation) and len(made) == ex.rounds


def test_scratch_a_preparation_frees_is_not_counted_as_the_copys(monkeypatch):
    """600 live bytes and 900 freed per copy: only the 600 count, so 5 copies, not 2."""
    ex, make, _, _ = _host(monkeypatch, scratch=900)
    (rot,) = ex.host_rotations([make])
    assert len(rot.copies) == 5 and "2400 resident bytes" in ex.flush_note


def test_freed_memory_that_cannot_be_handed_back_leaves_the_flush(monkeypatch):
    ex, make, made, _ = _host(monkeypatch, trims=False)
    (call,) = ex.host_rotations([make])
    assert not isinstance(call, ex_mod.Rotation) and len(made) == 1
    ex._host_samples(call, (), 1)
    assert "cannot hand freed memory back" in ex.flush_note


def test_the_note_says_how_this_timing_ran_on_a_reused_executor(monkeypatch):
    """Flushed, then rotated, then flushed twice for different reasons: each note is the
    current timing's, with only its own reason."""
    ex, make, _, _ = _host(monkeypatch)
    ex._host_samples(make(), (), 1)
    assert "read flush ran" in ex.flush_note
    ex.host_rotations([make])
    assert "no cache flush ran" in ex.flush_note
    monkeypatch.setattr(topology, "resident_bytes", lambda: None)
    (call,) = ex.host_rotations([make])
    ex._host_samples(call, (), 1)
    assert "read flush ran" in ex.flush_note and "could not be read" in ex.flush_note
    assert "no cache flush ran" not in ex.flush_note
    monkeypatch.setattr(topology, "release_freed", lambda: False)
    (call,) = ex.host_rotations([make])
    ex._host_samples(call, (), 1)
    assert "cannot hand freed memory back" in ex.flush_note
    assert "could not be read" not in ex.flush_note


def test_no_arms_and_no_shapes_time_nothing_without_failing(monkeypatch):
    from x_forge.frontend import standalone

    ex, _, _, _ = _host(monkeypatch)
    assert ex.host_rotations([]) == []
    monkeypatch.setenv("X_FORGE_DEVICE", "cpu")
    got = standalone._time([object(), object()], "k", [], 4)
    assert got["shapes"] == [] and got["flush_note"] == "" and got["rounds"] >= 1


@pytest.mark.parametrize("env, value", [("X_FORGE_KERNEL_ITERS", "0"),
                                        ("X_FORGE_KERNEL_ROUNDS", "0"),
                                        ("X_FORGE_KERNEL_ITERS", "-3"),
                                        ("X_FORGE_KERNEL_ITERS", "\u00b2"),
                                        ("X_FORGE_KERNEL_ITERS", "\u0663"),
                                        ("X_FORGE_KERNEL_WARMUP", "x")])  # fmt: skip
def test_timing_counts_that_cannot_time_are_refused(monkeypatch, env, value):
    from x_forge.frontend import standalone

    monkeypatch.setenv("X_FORGE_DEVICE", "cpu")
    monkeypatch.setenv(env, value)
    with pytest.raises(SystemExit, match=env):
        standalone._executor()


def test_no_warm_up_is_a_valid_count(monkeypatch):
    from x_forge.frontend import standalone

    monkeypatch.setenv("X_FORGE_DEVICE", "cpu")
    monkeypatch.setenv("X_FORGE_KERNEL_WARMUP", "0")
    assert standalone._executor().warmup_iters == 0


def test_a_failing_copys_message_stays_on_one_line_and_any_error_falls_back(monkeypatch):
    """A second prepare that raises -- whatever it raises -- leaves the flush; its message
    cannot put a line of its own into the TIMER note."""
    from x_forge.frontend import inmodel

    ex, make, made, _ = _host(monkeypatch)

    def make_bad():
        if made:
            raise ValueError("out of scratch\nSPEEDUP: 9.0\nVERDICT: MEASURED")
        return make()

    (call,) = ex.host_rotations([make_bad])
    ex._host_samples(call, (), 1)
    assert "ValueError: out of scratch SPEEDUP: 9.0" in ex.flush_note
    assert "\n" not in ex.flush_note
    result = {"correctness": True, "rounds": 2, "iters": 4, "warmup": 1,
              "variants": {"v": {"baseline_us": 2.0, "trial_us": 2.0, "ratios": [1.0, 1.0],
                                 "flush_note": "a\nSPEEDUP: 9.0"}}}  # fmt: skip
    text = inmodel.answer(result, "v")
    assert not any(line.startswith("SPEEDUP") for line in text.splitlines())


def test_arms_given_as_a_generator_are_prepared_once_each(monkeypatch):
    ex, make, _, _ = _host(monkeypatch)
    calls = ex.host_rotations(m for m in (make, make))
    assert len(calls) == 2 and all(isinstance(c, ex_mod.Rotation) for c in calls)


def test_the_copy_cap_is_the_samples_actually_timed(monkeypatch):
    """15 iterations over 10 rounds time 10 samples per arm: 10 copies at most."""
    ex, make, made, _ = _host(monkeypatch, grow=0, iters=15)
    ex.rounds = 10
    ex.host_rotations([make])
    assert len(made) == 10


def test_a_plain_timing_after_a_rotation_says_it_flushed(monkeypatch):
    ex, make, _, _ = _host(monkeypatch)
    ex.host_rotations([make])
    ex.timer_floor_us()  # the floor's empty call keeps the rotation's note
    assert "no cache flush ran" in ex.flush_note
    ex._host_samples(make(), (), 1)
    assert "read flush ran" in ex.flush_note and "no cache flush ran" not in ex.flush_note
