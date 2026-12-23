"""
Kernel Executor - Executes and measures Triton kernels using KernelBench framework

Correctness validation uses ai-bench's check_correctness, copy_model_weights,
and set_all_seeds utilities (shared with the benchmark harness).
"""

import logging
import tempfile
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from ai_bench import time as bench_time
from ai_bench.harness.runner.benchmark_compare import (
    check_correctness,
    copy_model_weights,
    set_all_seeds,
)
from ai_bench.utils import count_torch_flop, import_from_path

from x_forge.config import checked_band, noise_band
from x_forge.core.dtype_utils import make_rand_tensor
from x_forge.core.reference_workload import PreparedCall, ReferenceWorkload
from x_forge.models import ExecutionResult

logger = logging.getLogger(__name__)


class _Nothing:
    """A prepared call with nothing to restore and nothing to run: what the timer measures
    of itself."""

    def reset(self) -> None:
        pass

    def forward(self, *args) -> None:
        pass


_NOTHING = _Nothing()

# Kernels run in a row for the per-kernel increment: the lever arm that keeps one
# sample's noise out of the difference.
LAUNCH_PROBE = 8
# Elements between two probe kernels' memory (float32: 4 MiB, past a huge page), so no
# launch finds the cache line or page translation of an earlier one warm.
PROBE_STRIDE = 1 << 20


class _Kernels(_Nothing):
    """One 1-element kernel per tensor of ``ones``, launched as torch launches a kernel."""

    def __init__(self, ones):
        self.ones = list(ones)

    @property
    def n(self) -> int:
        return len(self.ones)

    def forward(self, *args) -> None:
        for one in self.ones:
            one.add_(1)


def _has_callable_attr(obj, attr_name):
    """Check if object has a callable attribute with the given name."""
    return hasattr(obj, attr_name) and callable(getattr(obj, attr_name))


def _host_call(fn: Callable, model, inputs) -> PreparedCall:
    """``fn`` on ``inputs`` as a call the host sampler times: the model's buffers restored,
    untimed, before each forward."""
    if isinstance(model, torch.nn.Module):
        buffers = {name: b.detach().clone() for name, b in model.named_buffers()}
        return PreparedCall(model, list(inputs), buffers)
    return PreparedCall(fn, list(inputs))


# What one more layer may cost the optimized arm beyond the original's and still count as
# the same: allocator rounding, relative to the layer's weights, with a floor for tiny ones.
LAYER_SLACK_SHARE = 0.05
LAYER_SLACK_MIN_BYTES = 64 << 10


def _allocated(device: str) -> int | None:
    """Bytes the framework's allocator holds in live tensors on *device*, or None (CPU)."""
    kind = torch.device(device).type
    backend = getattr(torch, kind, None)
    if kind not in ("xpu", "cuda") or backend is None or not hasattr(backend, "memory_allocated"):
        return None
    backend.synchronize()
    return int(backend.memory_allocated())


def tensor_bytes(*things) -> int:
    """Bytes of the tensors in *things*: modules' parameters and buffers, tensors, lists."""
    total = 0
    for t in things:
        if isinstance(t, torch.nn.Module):
            total += sum(x.numel() * x.element_size() for x in (*t.parameters(), *t.buffers()))
        elif isinstance(t, torch.Tensor):
            total += t.numel() * t.element_size()
        elif isinstance(t, (list, tuple)):
            total += tensor_bytes(*t)
    return total


def layer_cost(first: Callable, second: Callable, device: str, calls: int = 3) -> int | None:
    """What one more layer costs on the device: *first* and *second* each build (or take) one
    instance of the kernel with its own weights and call it; the memory held after *calls*
    calls of the second, beyond what was held after the first's, outputs freed.

    What belongs to a layer (its weight, or a copy of it kept by the kernel) is paid again
    for every layer; a buffer the kernel shares between calls (a split-K scratch, a library
    workspace) is paid once, with the first. A model with weight offload frees a layer's
    weights after it runs, but not a copy a kernel kept on the side: that copy is what fills
    the card, layer after layer. None where the device has no allocator count (CPU)."""
    import gc

    if _allocated(device) is None:
        return None
    held = []
    for run in (first, second):
        for _ in range(calls):
            out = run()
            del out
        gc.collect()
        held.append(_allocated(device))
    return max(0, held[1] - held[0])


def retained_problem(
    original: int | None, optimized: int | None, weight_bytes: int = 0
) -> str | None:
    """Why the optimized arm costs more per layer than the original, or None. *original* and
    *optimized* are each arm's ``layer_cost``; *weight_bytes* one layer's weights."""
    if optimized is None or original is None:
        return None
    slack = max(LAYER_SLACK_MIN_BYTES, LAYER_SLACK_SHARE * weight_bytes)
    extra = optimized - original
    if extra <= slack:
        return None
    return (
        f"MEMORY: one more layer costs the optimized kernel {extra / 2**20:.1f} MiB more on the "
        f"device than the baseline ({optimized / 2**20:.1f} MiB against {original / 2**20:.1f} MiB "
        f"a layer, its weights {weight_bytes / 2**20:.1f} MiB, outputs freed). Something kept for "
        "each weight -- a converted copy beside the original, filled at the first call or at "
        "load -- is paid again for every layer of the model, and weight offload never frees it. "
        "Convert once in Model.__init__ (the load step) and replace the original, or convert at "
        "each call. A buffer shared by every call (a split-K scratch, a workspace) is fine."
    )


@dataclass
class ComparisonResult:
    """Result of comparing original vs optimized kernel performance."""

    original_time_us: float
    optimized_time_us: float
    speedup: float
    original_tflops: float | None = None
    optimized_tflops: float | None = None
    original_correct: bool = True
    optimized_correct: bool = True
    is_slower: bool = False
    feedback_message: str = ""
    # Set when the arms could not be told apart: ``speedup`` is then not a result.
    verdict: str | None = None


def combine_swapped(run_ab: tuple, run_ba: tuple) -> tuple[float, float, list[float]]:
    """``(a_us, b_us, ratios)`` of two :meth:`KernelBenchExecutor.time_interleaved` runs, the
    first with a in the first slot, the second with the slots swapped. A slot's bias multiplies
    both rounds' ratios, and sqrt(r1 / r2) cancels it."""
    (a1, b1, r1), (b2, a2, r2) = run_ab, run_ba
    ratios = [(x / y) ** 0.5 for x, y in zip(r1, r2, strict=True)]
    return (a1 * a2) ** 0.5, (b1 * b2) ** 0.5, ratios


def no_change_message(speedup: float, band: float, original_us: float, optimized_us: float) -> str:
    """Feedback for a ratio inside the noise band: not a regression, not a win."""
    return (f"NO MEASURABLE CHANGE: {speedup:.3f}x, within {band:.0%} of the original "
            f"(Original: {original_us:.2f}μs, Optimized: {optimized_us:.2f}μs). Not a "
            "regression and not a win: try a change that moves the bottleneck.")  # fmt: skip


# The host flush reads this many times the last-level cache of the CPUs a run may use; a
# rotation puts as many bytes of other copies between two uses of one.
HOST_FLUSH_LLC_MULTIPLE = 2


class Rotation:
    """Independently prepared copies of one call, timed in turn: each finds its data as a
    model's loop finds it, out of cache because the others ran since, while the threads that
    run them stay busy -- a flush between calls would let them sleep. A copy is restored
    untimed after its call, so the next use starts from the initial state too."""

    def __init__(self, copies):
        self.copies = list(copies)
        self._next = 0

    def turn(self):
        one = self.copies[self._next]
        self._next = (self._next + 1) % len(self.copies)
        return one

    def __call__(self, *args):
        one = self.turn()
        one.forward(*args)
        _restore(one)


def _one_line(exc: BaseException) -> str:
    """An exception as one bounded line: its text goes into notes that a reader parses by
    line, where a line of its own could read as a field."""
    return " ".join(f"{type(exc).__name__}: {exc}".split())[:300]


def _restore(call) -> None:
    reset = getattr(call, "reset", None)
    if reset is not None:
        reset()


class KernelBenchExecutor:
    """
    Executes GPU kernels using KernelBench-style testing.

    Supports XPU, CUDA, and CPU devices.
    """

    def __init__(
        self,
        device: str = "xpu",
        warmup_iters: int = 200,
        benchmark_iters: int = 200,
        rounds: int = 10,
        min_effect: float | None = None,
        require_correctness: bool = True,
        rtol: float = 1e-2,
        atol: float = 1e-5,
    ):
        """
        Initialize executor.

        Args:
            device: Target device (xpu, cuda, cpu)
            warmup_iters: Warmup iterations (200 recommended for GPU)
            benchmark_iters: Benchmark iterations
            require_correctness: If True, validate output correctness (default: True)
            rtol: Relative tolerance for correctness check (default: 1e-2)
            atol: Absolute tolerance for correctness check (default: 1e-5)
        """
        self.device = device
        self.warmup_iters = warmup_iters
        self.benchmark_iters = benchmark_iters
        self.rounds = rounds
        # The smallest speedup reported as one. Identical builds can still differ by a
        # small consistent margin even with interleaving and slot swapping; anything inside
        # this band is reported as indistinguishable, not a result.
        self.min_effect = noise_band() if min_effect is None else checked_band(min_effect)
        self.require_correctness = require_correctness
        self.rtol = rtol
        self.atol = atol
        self._temp_dir = None
        self._module_counter = 0
        self.flush_note = ""
        # Whether the host's calls are timed over a rotation (host_rotations), and why not.
        self._rotating, self._no_rotation = False, ""

    def time(
        self,
        fn: Callable,
        args: tuple,
        warmup: int | None = None,
        rep: int | None = None,
    ) -> float:
        """
        Measure execution time of the provided function.

        Uses ai_bench.time() which dispatches to the correct backend:
          - xpu/cuda → time_gpu() with hardware events, L2 flush, dummy matmul
          - cpu      → time_cpu() with torch profiler

        Args:
            fn: Function to measure
            args: Arguments to pass to the function
            warmup: Warmup iterations
            rep: Measurement iterations

        Returns:
            Mean runtime in microseconds
        """
        warmup = warmup or self.warmup_iters
        rep = rep or self.benchmark_iters

        return bench_time(fn, args, warmup=warmup, rep=rep, device=torch.device(self.device))

    def time_forward(self, call, args: tuple) -> float:
        """Device time of ``call.forward`` alone; buffer restore and cache flush run untimed.

        On a device other than a GPU or the host this is :meth:`time` on the whole call
        (restore plus forward).
        """
        device = torch.device(self.device)
        if device.type not in ("xpu", "cuda", "cpu"):
            return self.time(call, args)
        for _ in range(self.warmup_iters):
            call(*args)
        times = sorted(self._forward_samples(call, args, self.benchmark_iters))
        if len(times) >= 10:
            times = times[1:-1]
        return sum(times) / len(times)

    def timer_floor_us(self) -> float | None:
        """The timer's own cost per sample, in microseconds, measured as a timing is taken
        (reset, flush, queue fill, then the timed call; the median of as many samples).

        On a device: one 1-element kernel's reading, less what each further one adds when
        :data:`LAUNCH_PROBE` run in a row, each on its own cold memory -- the first
        kernel's launch and the timer's events, without a kernel's work (a cold one's). On the host: a call that runs nothing. Both
        readings it rests on are kept in :attr:`timer_floor_detail`. Raises ``ValueError``
        when the readings contradict each other (a further kernel adding nothing, or more
        than the first one's whole reading). None where :meth:`time_forward` falls back to :meth:`time`."""
        kind = torch.device(self.device).type
        if kind not in ("xpu", "cuda", "cpu"):
            return None
        if getattr(self, "_floor_us", None) is None:
            from statistics import median

            empty = median(self._forward_samples(_NOTHING, (), self.benchmark_iters))
            if kind == "cpu":
                self.timer_floor_detail = {"empty_us": empty}
                self._floor_us = empty
                return self._floor_us
            # Each launch updates its own element, a stride apart, so after the window's
            # flush every one finds its memory as cold as the first does.
            buf = torch.zeros(LAUNCH_PROBE * PROBE_STRIDE, device=self.device)
            ones = [buf[i * PROBE_STRIDE : i * PROBE_STRIDE + 1] for i in range(LAUNCH_PROBE)]
            calls = {1: _Kernels(ones[:1]), LAUNCH_PROBE: _Kernels(ones)}
            for call in calls.values():
                for _ in range(self.warmup_iters):
                    call.forward()
            t = {n: median(self._forward_samples(c, (), self.benchmark_iters))
                 for n, c in calls.items()}  # fmt: skip
            each = (t[LAUNCH_PROBE] - t[1]) / (LAUNCH_PROBE - 1)
            if not 0 < each <= t[1]:
                raise ValueError(f"the launch probe is inconsistent: one kernel read {t[1]:.2f} "
                                 f"us, each further one {each:.2f} us")  # fmt: skip
            self.timer_floor_detail = {"empty_us": empty, "one_kernel_us": t[1],
                                       "each_further_us": each}  # fmt: skip
            self._floor_us = t[1] - each
        return self._floor_us

    def _forward_samples(self, call, args: tuple, iters: int) -> list[float]:
        """*iters* device timings of ``call.forward`` in microseconds.

        Buffer restore and a cache flush run untimed before each; a dummy matmul then
        fills the queue so the host has enqueued the end event before a short kernel
        finishes, and launch latency is not timed as kernel time. On the host a call is
        done when it returns, so each is timed by the host clock around it.
        """
        device = torch.device(self.device)
        if device.type == "cpu":
            return self._host_samples(call, args, iters)
        if not hasattr(self, "_flush"):
            self._flush = torch.empty(256 * 1024 * 1024, dtype=torch.int8, device=device)
            self._fill = torch.randn(1024, 1024, device=device)
        events = [
            (
                torch.Event(device=device, enable_timing=True),
                torch.Event(device=device, enable_timing=True),
            )
            for _ in range(iters)
        ]
        for start, end in events:
            call.reset()
            self._flush.zero_()
            torch.matmul(self._fill, self._fill)
            start.record()
            call.forward(*args)
            end.record()
        torch.accelerator.synchronize()
        return [start.elapsed_time(end) * 1e3 for start, end in events]

    def host_rotations(self, makes, args: tuple = ()) -> list:
        """One call per arm from ``makes`` (each prepares a fresh, independent copy). On the
        host, each arm is a :class:`Rotation` over as many copies as it takes for the ones
        after the first to hold :data:`HOST_FLUSH_LLC_MULTIPLE` times the last-level cache
        in resident memory -- what a flush puts between two calls. The arms are prepared in
        turn, a copy each per pass, so no arm's memory is all older than another's, and what
        a copy holds is the resident growth its own preparation caused, after freed memory
        is handed back. When that cannot be measured or reached (memory not readable, freed
        memory that cannot be handed back, a copy that will not prepare, as many copies as
        timed samples), every arm is one plain call timed after a flush, and
        :attr:`flush_note` says why. Off the host, one plain call per arm."""
        self._rotating, self._no_rotation = False, ""
        makes = list(makes)
        first = [make() for make in makes]
        if not first or torch.device(self.device).type != "cpu":
            return first
        from x_forge.core.topology import placement, release_freed, resident_bytes

        llc = placement().get("llc_bytes")
        if llc is None:
            return first  # no flush either: the unknown-cache note says so when timed
        target = HOST_FLUSH_LLC_MULTIPLE * llc
        for one in first:
            one(*args)
            _restore(one)
        copies = [[one] for one in first]
        held = [0] * len(first)
        why = None
        if not release_freed():
            # Freed scratch would stay resident and count as a copy's: growth would not be
            # what the copies hold.
            why = "this process cannot hand freed memory back, so its growth is not the copies'"
        # A copy beyond one per timed sample (time_interleaved's rounds of equal size) is
        # never timed; at least the first is.
        rounds = max(self.rounds, 1)
        cap = max(rounds * max(1, self.benchmark_iters // rounds), 1)
        while why is None and min(held) < target:
            for arm, make in enumerate(makes):
                if held[arm] >= target:
                    continue
                n = len(copies[arm])
                if n >= cap:
                    why = (f"{n} copies, one per timed sample, held {held[arm]} resident bytes, "
                           f"short of {target}")  # fmt: skip
                    break
                before = resident_bytes()
                try:
                    copy = make()
                    copy(*args)
                    _restore(copy)
                except Exception as exc:  # a build whose prepare runs only once falls back too
                    why = f"preparing copy {n + 1} failed ({_one_line(exc)})"
                    break
                release_freed()  # what the preparation freed is not the copy's
                after = resident_bytes()
                if before is None or after is None:
                    why = "this process's resident memory could not be read"
                    break
                copies[arm].append(copy)
                held[arm] += max(after - before, 0)
        if why is not None:
            self._no_rotation = f" Rotation over copies was not used: {why}."
            return first
        self._rotating = True
        self.flush_note = (
            f" Each arm was timed in turn over independently prepared copies "
            f"({', '.join(str(len(c)) for c in copies)}), prepared alternately; the copies "
            f"after each arm's first added {', '.join(str(h) for h in held)} resident bytes, "
            f"at least {HOST_FLUSH_LLC_MULTIPLE}x the {llc}-byte last-level cache. Each was "
            "restored untimed after its call, and no cache flush ran."
        )
        return [Rotation(c) for c in copies]

    def _host_samples(self, call, args: tuple, iters: int) -> list[float]:
        """*iters* host timings of ``call.forward`` in microseconds, each after an untimed
        restore and a read over twice the last-level cache of the CPUs this run may use
        (none when that cache's size is unknown, as the result then says). A read evicts
        without leaving the cache full of modified lines, which a model's call does not
        find either: a write would make every miss of the timed call write one back too."""
        import time

        if isinstance(call, Rotation):
            out = []
            for _ in range(iters):
                one = call.turn()
                t = time.perf_counter_ns()
                one.forward(*args)
                out.append((time.perf_counter_ns() - t) / 1e3)
                _restore(one)
            return out
        if not hasattr(self, "_host_flush"):
            from x_forge.core.topology import placement

            llc = placement().get("llc_bytes")
            if llc is None:
                self._flush_desc = (
                    " The last-level cache size of these CPUs is unknown (not every cache "
                    "slice's size is in sysfs): "
                    "no cache flush ran before the timed calls, so inputs may be timed from cache."
                )
                self._host_flush = None
            else:
                # Written once here, so its pages exist; each flush then only reads it.
                self._host_flush = torch.zeros(HOST_FLUSH_LLC_MULTIPLE * llc, dtype=torch.int8)
                # A fact for the reader, not a correction: the flush is a parallel read on
                # torch's pool. A call that runs its own team may find it asleep after the
                # flush; a Rotation (host_rotations) keeps it busy instead.
                self._flush_desc = (
                    f" Before each timed call a {self._host_flush.numel()}-byte read flush ran on "
                    f"torch's thread pool ({torch.get_num_threads()} threads), right before "
                    "the call."
                )
        # Said for every timing this way, with the reason rotation was not used this time; a
        # rotation's note stands (a flush then times only what was not rotated, a floor).
        # A rotation's note stands for the timer's own floor (a call that runs nothing); any
        # other call timed here was timed after a flush, and the note says so.
        if not (self._rotating and call is _NOTHING):
            self._rotating = False
            self.flush_note = self._flush_desc + self._no_rotation
        out = []
        for _ in range(iters):
            call.reset()
            if self._host_flush is not None:
                self._host_flush.sum(dtype=torch.int64)
            t = time.perf_counter_ns()
            call.forward(*args)
            out.append((time.perf_counter_ns() - t) / 1e3)
        return out

    def time_interleaved(self, call_a, args_a: tuple, call_b, args_b: tuple):
        """Time two calls in alternating rounds; returns ``(a_us, b_us, ratios)``.

        Timing one arm after the other puts whatever drifts in between -- clocks,
        temperature, caches -- on one arm, and identical code then measures as a
        speedup. Here each round times both, in alternating order, so drift and order
        effects land on both arms. Times are medians of all samples; *ratios* holds
        each round's ``median(a) / median(b)``.
        """
        from statistics import median

        for call, args in ((call_a, args_a), (call_b, args_b)):
            for _ in range(self.warmup_iters):
                call(*args)
        per_round = max(1, self.benchmark_iters // self.rounds)
        a_all, b_all, ratios = [], [], []
        for r in range(self.rounds):
            order = ((call_a, args_a), (call_b, args_b))
            if r % 2:
                order = order[::-1]
            samples = {id(c): self._forward_samples(c, a, per_round) for c, a in order}
            a_r, b_r = samples[id(call_a)], samples[id(call_b)]
            a_all += a_r
            b_all += b_r
            ratios.append(median(a_r) / median(b_r))
        return median(a_all), median(b_all), ratios

    @torch.no_grad()
    def execute(
        self,
        kernel_code: str,
        kernel_name: str | None = None,
        input_shapes: list[tuple[int, ...]] | None = None,
        inputs: list | None = None,
        flop: float | None = None,
        reference_fn: Callable | None = None,
        dtype=None,
        init_args: list | None = None,
        input_dtypes: list | None = None,
    ) -> ExecutionResult:
        """
        Execute kernel and measure performance.

        Args:
            kernel_code: Triton kernel source code
            kernel_name: Name of kernel function (optional if using KernelBench Model format)
            input_shapes: Input tensor shapes (used if inputs not provided)
            inputs: Pre-created input tensors
            flop: Number of floating-point operations (for TFLOPS calculation)
            reference_fn: Optional reference function for validation
            dtype: Torch dtype for input tensors
            init_args: Positional args for Model.__init__ (from spec inits section)

        Returns:
            ExecutionResult with timing and correctness info
        """
        try:
            # Compile kernel module
            module = self._compile_module(kernel_code)
            if module is None:
                return ExecutionResult(
                    success=False,
                    error_message="Failed to compile kernel module",
                )

            fn, _model, inputs = self.prepare_workload(
                module,
                kernel_name=kernel_name,
                input_shapes=input_shapes,
                inputs=inputs,
                dtype=dtype,
                init_args=init_args,
                input_dtypes=input_dtypes,
            )

            # On the host every timed call restores the module's buffers as they were before
            # any forward, so they are saved before the one that checks for errors.
            host = (
                _host_call(fn, _model, inputs) if torch.device(self.device).type == "cpu" else None
            )

            # Run once to check for errors, measuring what one more layer costs.
            try:
                retained, weight_bytes = self._layer_cost(
                    module, kernel_name, init_args, fn, _model, inputs, dtype
                )
                output = fn(*inputs)
            except Exception as e:
                return ExecutionResult(
                    success=False,
                    error_message=f"Kernel execution failed: {e}",
                )

            # Benchmark. On the host, the forward alone after an untimed restore and cache
            # flush, as on the reference path.
            if host is not None:
                time_us = self.time_forward(host, tuple(inputs))
            else:
                time_us = self.time(fn, tuple(inputs))
            logger.info(f"Execution time: {time_us:.2f} μs")

            # Calculate TFLOPS if flop count provided
            tflops = None
            actual_flop = flop
            if actual_flop is None:
                try:
                    actual_flop = count_torch_flop(fn, tuple(inputs))
                except Exception as e:
                    logger.debug(f"Could not count FLOPs: {e}")

            if actual_flop and time_us > 0:
                tflops = actual_flop / time_us / 1e6

            # Validate correctness if reference provided
            output_correct = None
            if reference_fn and self.require_correctness:
                try:
                    ref_output = reference_fn(*inputs)
                    output_correct = check_correctness(
                        ref_output, output, rtol=self.rtol, atol=self.atol
                    )
                except Exception as e:
                    logger.warning(f"Reference validation failed: {e}")

            return ExecutionResult(
                success=True,
                execution_time_ms=time_us / 1000,  # Convert to ms
                tflops=tflops,
                output_correct=output_correct,
                retained_bytes=retained,
                layer_weight_bytes=weight_bytes,
            )

        except Exception as e:
            import traceback

            return ExecutionResult(
                success=False,
                error_message=str(e),
                error_traceback=traceback.format_exc(),
            )

    def _layer_cost(self, module, kernel_name, init_args, fn, model, inputs, dtype):
        """``layer_cost`` of this arm and one layer's weight bytes, or (None, 0): the arm as
        prepared is the first layer; the second is the same Model class built again with
        another seed (its own weights), or, for a plain function, the same inputs copied."""
        if _allocated(self.device) is None:
            return None, 0
        with torch.no_grad():
            if model is not None:
                built = {}  # the second layer is built inside its own measurement

                def second():
                    if "model" not in built:
                        set_all_seeds(7)
                        _, again = self._get_callable(module, kernel_name, init_args=init_args)
                        again = again.to(torch.device(self.device))
                        built["model"] = (again.to(dtype) if dtype is not None else again).eval()
                        built["bytes"] = tensor_bytes(built["model"])
                    return built["model"].forward(*inputs)

            else:
                built = {"bytes": tensor_bytes(list(inputs))}

                def second():
                    if "copies" not in built:  # the same inputs, their own tensors
                        built["copies"] = [
                            t.clone() if isinstance(t, torch.Tensor) else t for t in inputs
                        ]
                    return fn(*built["copies"])

            try:
                cost = layer_cost(lambda: fn(*inputs), second, self.device)
            except Exception as e:  # the second build is the check's: the arm is judged by its run
                logger.warning(f"Could not measure what one more layer costs: {e}")
                return None, 0
            weights = built.get("bytes", 0)
            built.clear()
            return cost, weights

    def prepare_workload(
        self,
        module,
        kernel_name: str | None = None,
        input_shapes: list[tuple[int, ...]] | None = None,
        inputs: list | None = None,
        dtype=None,
        init_args: list | None = None,
        input_dtypes: list | None = None,
    ) -> tuple[Callable, Any, list]:
        """Prepare the same model and inputs for benchmarking and profiling."""
        fn, model = self._get_callable(module, kernel_name, init_args=init_args)
        if fn is None:
            raise ValueError(
                f"Could not find callable (no Model class or function '{kernel_name}')"
            )

        if inputs is None:
            if _has_callable_attr(model, "get_example_inputs"):
                inputs = model.get_example_inputs(input_shapes, self.device)
            elif input_shapes:
                inputs = self._create_inputs(input_shapes, dtype=dtype, input_dtypes=input_dtypes)
            else:
                raise ValueError("No inputs or input_shapes provided")

        device = torch.device(self.device)
        if model is not None and hasattr(model, "to"):
            model = model.to(device)
            if dtype is not None:
                model = model.to(dtype)
            model.eval()
            fn = model.forward
        inputs = [inp.to(device) if hasattr(inp, "to") else inp for inp in inputs]
        return fn, model, inputs

    def _check_correctness(
        self,
        original_code: str,
        optimized_code: str,
        kernel_name: str | None,
        input_shapes: list[tuple[int, ...]],
        dtype=None,
        init_args: list | None = None,
        input_dtypes: list | None = None,
    ) -> bool:
        """
        Check if optimized kernel produces same outputs as original.

        Uses ai-bench utilities (check_correctness, copy_model_weights,
        set_all_seeds) — the same code path used by the benchmark harness.

        Args:
            original_code: Original kernel code
            optimized_code: Optimized kernel code
            kernel_name: Kernel function name (or "Model" for Model-based kernels)
            input_shapes: Input tensor shapes
            dtype: Torch dtype for inputs

        Returns:
            True if outputs match within tolerance
        """
        try:
            device = torch.device(self.device)

            # Compile original with deterministic init
            set_all_seeds(42)
            original_module = self._compile_module(original_code)
            if original_module is None:
                logger.warning("Failed to compile original kernel")
                return False

            original_fn, original_model = self._get_callable(
                original_module, kernel_name, init_args=init_args
            )
            if original_fn is None:
                logger.warning("Failed to get original callable")
                return False

            if original_model is not None:
                # Run in eval mode instead of training mode.
                original_model.eval()
                original_model = original_model.to(device)
                if dtype is not None:
                    original_model = original_model.to(dtype)
                original_fn = original_model.forward

            # Compile optimized with same seed
            set_all_seeds(42)
            optimized_module = self._compile_module(optimized_code)
            if optimized_module is None:
                logger.warning("Failed to compile optimized kernel")
                return False

            optimized_fn, optimized_model = self._get_callable(
                optimized_module, kernel_name, init_args=init_args
            )
            if optimized_fn is None:
                logger.warning("Failed to get optimized callable")
                return False

            if optimized_model is not None:
                # Run in eval mode instead of training mode.
                optimized_model.eval()
                optimized_model = optimized_model.to(device)
                if dtype is not None:
                    optimized_model = optimized_model.to(dtype)
                optimized_fn = optimized_model.forward

            # Copy weights from original to optimized (ai-bench utility)
            if original_model is not None and optimized_model is not None:
                weights_copied = copy_model_weights(original_model, optimized_model)
                if not weights_copied:
                    logger.warning("Could not copy weights - using seed-based initialization")

            # Shared inputs with deterministic seed
            set_all_seeds(123)
            if _has_callable_attr(original_model, "get_example_inputs"):
                inputs = original_model.get_example_inputs(input_shapes, self.device)
            else:
                inputs = self._create_inputs(input_shapes, dtype=dtype, input_dtypes=input_dtypes)

            inputs_orig = [inp.clone() for inp in inputs]
            inputs_opt = [inp.clone() for inp in inputs]

            with torch.no_grad():
                original_output = original_fn(*inputs_orig)
                optimized_output = optimized_fn(*inputs_opt)

            # Normalize outputs before comparison:
            # - Some kernels (like this one) explicitly return .cpu() tensors;
            #   move both to CPU so check_correctness doesn't see a device mismatch.
            # - Cast optimized output to original's dtype so a float16→float32
            #   conversion in the optimized kernel doesn't fail dtype comparison.

            if isinstance(optimized_output, torch.Tensor):
                if original_output.dtype != optimized_output.dtype:
                    original_output = original_output.to(optimized_output.dtype)

            # Compare using ai-bench's check_correctness
            return check_correctness(
                original_output, optimized_output, rtol=self.rtol, atol=self.atol
            )

        except Exception as e:
            logger.error(f"Correctness validation error: {e}")
            import traceback

            logger.debug(traceback.format_exc())
            return False

    def compare_kernels(
        self,
        original_code: str,
        optimized_code: str,
        kernel_name: str | None = None,
        input_shapes: list[tuple[int, ...]] | None = None,
        inputs: list | None = None,
        flop: float | None = None,
        reference_fn: Callable | None = None,
        dtype=None,
        init_args: list | None = None,
        input_dtypes: list | None = None,
    ) -> ComparisonResult:
        """
        Compare performance AND correctness of original vs optimized kernel.

        This is the main method used by the CoVeR agent to evaluate
        optimization results and get feedback.

        Args:
            original_code: Original Triton kernel code
            optimized_code: Optimized Triton kernel code
            kernel_name: Name of kernel function (optional if using KernelBench Model format)
            input_shapes: Input tensor shapes
            inputs: Pre-created input tensors (will be copied for each test)
            flop: Number of floating-point operations
            reference_fn: Reference function for correctness validation
            dtype: Torch dtype for input tensors

        Returns:
            ComparisonResult with speedup and feedback message for CoVeR
        """

        outputs_match = self._check_correctness(
            original_code=original_code,
            optimized_code=optimized_code,
            kernel_name=kernel_name or "Model",
            input_shapes=input_shapes,
            dtype=dtype,
            init_args=init_args,
            input_dtypes=input_dtypes,
        )

        if not outputs_match:
            return ComparisonResult(
                original_time_us=0.0,
                optimized_time_us=0.0,
                speedup=0.0,
                optimized_correct=False,
                feedback_message="CORRECTNESS FAILURE: reference validation failed",
            )

        original_result = self.execute(
            original_code,
            kernel_name,
            input_shapes,
            inputs,
            flop,
            reference_fn,
            dtype=dtype,
            init_args=init_args,
            input_dtypes=input_dtypes,
        )
        if not original_result.success:
            return ComparisonResult(
                original_time_us=0.0,
                optimized_time_us=0.0,
                speedup=0.0,
                original_correct=False,
                optimized_correct=False,
                feedback_message=f"FAILURE: Original kernel failed: {original_result.error_message}",
            )
        optimized_result = self.execute(
            optimized_code,
            kernel_name,
            input_shapes,
            inputs,
            flop,
            reference_fn,
            dtype=dtype,
            init_args=init_args,
            input_dtypes=input_dtypes,
        )
        if not optimized_result.success:
            return ComparisonResult(
                original_time_us=original_result.execution_time_ms * 1000,
                optimized_time_us=0.0,
                speedup=0.0,
                optimized_correct=False,
                feedback_message=f"FAILURE: Optimized kernel failed: {optimized_result.error_message}",
            )

        problem = retained_problem(original_result.retained_bytes, optimized_result.retained_bytes,
                                   original_result.layer_weight_bytes or 0)  # fmt: skip
        if problem:
            return ComparisonResult(
                original_time_us=original_result.execution_time_ms * 1000,
                optimized_time_us=0.0,
                speedup=0.0,
                optimized_correct=False,
                feedback_message=problem,
            )

        # Calculate times and speedup
        original_time_us = original_result.execution_time_ms * 1000
        optimized_time_us = optimized_result.execution_time_ms * 1000
        speedup = original_time_us / optimized_time_us if optimized_time_us > 0 else 0.0
        agree, note = True, ""
        if torch.device(self.device).type == "cpu":
            # As on the reference path: both arms in alternating rounds on the same inputs,
            # twice with the slots swapped, so drift and slot bias land on both.
            prep = {"kernel_name": kernel_name, "input_shapes": input_shapes, "dtype": dtype,
                    "init_args": init_args, "input_dtypes": input_dtypes}  # fmt: skip
            try:
                original_time_us, optimized_time_us, ratios = self._host_swapped_ratios(
                    original_code, optimized_code, inputs, prep
                )
            except Exception as exc:
                return ComparisonResult(
                    original_time_us=0.0,
                    optimized_time_us=0.0,
                    speedup=0.0,
                    optimized_correct=False,
                    feedback_message=f"FAILURE: timing the two kernels failed: {exc}",
                )
            speedup = sorted(ratios)[len(ratios) // 2]
            agree = min(ratios) > 1 or max(ratios) < 1
            note = (
                f" Timed in {self.rounds} alternating rounds, twice with the slots swapped; "
                f"per-round speedup {min(ratios):.3f}-{max(ratios):.3f}x."
                + ("" if agree else " The rounds straddle 1.0.")
                + self.flush_note
            )

        # Check correctness
        original_correct = original_result.output_correct is not False

        # Slower only at the noise band's edge or past it: strictly inside it, neither a
        # regression nor a win. Rounds that straddle 1.0 are neither.
        is_slower = agree and speedup <= 1.0 - self.min_effect
        within_noise = not is_slower and (not agree or speedup < 1.0 + self.min_effect)

        # Generate feedback message for CoVeR agent
        feedback_parts = []

        if within_noise:
            feedback_parts.append(no_change_message(speedup, self.min_effect,
                                                    original_time_us, optimized_time_us))  # fmt: skip
        elif is_slower:
            slowdown = 1.0 / speedup if speedup > 0 else float("inf")
            feedback_parts.append(
                f"PERFORMANCE REGRESSION: Optimized kernel is {slowdown:.2f}x SLOWER than original. "
                f"Original: {original_time_us:.2f}μs, Optimized: {optimized_time_us:.2f}μs. "
                f"The optimization made performance worse. Please try a different approach."
            )
        elif speedup >= 1.0:
            orig_tflops = original_result.tflops or 0
            opt_tflops = optimized_result.tflops or 0

            if speedup >= 2.0:
                feedback_parts.append(
                    f"SUCCESS: Excellent optimization! {speedup:.2f}x speedup achieved. "
                    f"Original: {original_time_us:.2f}μs ({orig_tflops:.2f} TFLOPS), "
                    f"Optimized: {optimized_time_us:.2f}μs ({opt_tflops:.2f} TFLOPS). "
                    f"Correctness verified: outputs match within tolerance."
                )
            elif speedup >= 1.2:
                feedback_parts.append(
                    f"SUCCESS: Good optimization! {speedup:.2f}x speedup achieved. "
                    f"Original: {original_time_us:.2f}μs, Optimized: {optimized_time_us:.2f}μs. "
                    f"Correctness verified. Consider additional optimizations for further improvement."
                )
            else:
                feedback_parts.append(
                    f"MARGINAL: Only {speedup:.2f}x speedup achieved. "
                    f"Original: {original_time_us:.2f}μs, Optimized: {optimized_time_us:.2f}μs. "
                    f"Correctness verified. Consider more aggressive optimizations."
                )

        feedback_message = " ".join(feedback_parts) + note

        return ComparisonResult(
            original_time_us=original_time_us,
            optimized_time_us=optimized_time_us,
            speedup=speedup,
            original_tflops=original_result.tflops,
            optimized_tflops=optimized_result.tflops,
            original_correct=original_correct,
            optimized_correct=True,
            is_slower=is_slower,
            verdict="INDISTINGUISHABLE" if within_noise else None,
            feedback_message=feedback_message,
        )

    def _host_swapped_ratios(self, a_code: str, b_code: str, inputs, prep: dict):
        """:meth:`_swapped_ratios` for a kernel whose inputs the spec gives: per-round ``a/b``
        speedups on the host, with the slot each arm is built and timed in cancelled, every
        call reading the same input tensors. Returns ``(a_us, b_us, ratios)``."""
        runs = []
        for first, second in ((a_code, b_code), (b_code, a_code)):
            calls = []
            for code in (first, second):
                module = self._compile_module(code)
                if module is None:
                    raise ValueError("Failed to compile kernel module")
                fn, model, inputs = self.prepare_workload(module, inputs=inputs, **prep)
                calls.append(_host_call(fn, model, inputs))
            # Exact, as on the reference path: both arms read these tensors, so a call that
            # writes them hands every later call, the other arm's too, inputs it did not get.
            for call, code in zip(calls, (first, second), strict=True):
                before = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]
                call(*inputs)
                if any(isinstance(x, torch.Tensor) and not torch.equal(x, y)
                       for x, y in zip(before, inputs, strict=True)):  # fmt: skip
                    arm = "original" if code is a_code else "optimized"
                    raise ValueError(f"the {arm} kernel writes its inputs, which both arms "
                                     "share: mutating inputs requires a host benchmark with "
                                     "resets")  # fmt: skip
            runs.append(self.time_interleaved(calls[0], tuple(inputs), calls[1], tuple(inputs)))
        return combine_swapped(*runs)

    def compare_reference_workload(
        self,
        reference_code: str,
        original_code: str,
        optimized_code: str,
        baseline_us: float | None = None,
        spec_workload: dict | None = None,
    ) -> ComparisonResult:
        """Validate reference-owned inputs and state before timing repeated calls."""
        try:
            with torch.no_grad():
                workload = ReferenceWorkload.prepare(
                    self._compile_module,
                    reference_code,
                    original_code,
                    optimized_code,
                    self.device,
                    self.rtol,
                    self.atol,
                    spec_workload,
                )
                # Before validate: its calls would fill a cache, and a full cache keeps nothing
                # new. What one more layer costs each arm: its model, then a copy of it built
                # before any call (its own weight tensors) as the second layer.
                kept, weights = {}, 0
                for arm in ("original", "optimized") if _allocated(self.device) is not None else ():
                    model = getattr(workload, arm)
                    again = deepcopy(model)
                    weights = weights or tensor_bytes(model)
                    call, later = workload.prepare_call(model), {}

                    def second(again=again, later=later):
                        if "call" not in later:  # on the device inside its own measurement
                            later["call"] = workload.prepare_call(again)
                        return later["call"](*later["call"].inputs)

                    try:
                        kept[arm] = layer_cost(
                            lambda call=call: call(*call.inputs), second, self.device
                        )
                    finally:
                        call.reset()  # validate compares the initial buffers
                        model.cpu()
                        again.cpu()
                    del call, again
                problem = retained_problem(kept.get("original"), kept.get("optimized"), weights)
                if problem:
                    return ComparisonResult(
                        original_time_us=0.0,
                        optimized_time_us=0.0,
                        speedup=0.0,
                        optimized_correct=False,
                        feedback_message=problem,
                    )
                workload.validate()
                verdict, note = None, ""
                interleaved = torch.device(self.device).type in ("xpu", "cuda", "cpu")
                if interleaved:
                    # Both arms, every time, in alternating rounds, twice with the slots
                    # swapped (see _swapped_ratios), so drift and slot bias land on both.
                    original_time, optimized_time, ratios = self._swapped_ratios(
                        workload, reference_code, original_code, optimized_code, spec_workload
                    )
                    speedup = sorted(ratios)[len(ratios) // 2]
                    agree = min(ratios) > 1 or max(ratios) < 1
                    if not agree or abs(speedup - 1.0) < self.min_effect:
                        verdict = "INDISTINGUISHABLE"
                    note = (
                        f" Timed in {self.rounds} alternating rounds, twice with the slots "
                        f"swapped; per-round speedup {min(ratios):.3f}-{max(ratios):.3f}x"
                        + (
                            f", within {self.min_effect:.0%} of 1.0 or straddling it: not "
                            "distinguishable from no change."
                            if verdict
                            else "."
                        )
                    )
                else:
                    original_time = baseline_us
                    if original_time is None:
                        original_time = workload.measure(workload.original, self.time_forward)
                    optimized_time = workload.measure(workload.optimized, self.time_forward)
                    speedup = original_time / optimized_time if optimized_time > 0 else 0.0
                    if abs(speedup - 1.0) < self.min_effect:
                        verdict = "INDISTINGUISHABLE"
                if original_time <= 0 or optimized_time <= 0:
                    raise ValueError("Benchmark timings must be positive")
                return ComparisonResult(
                    original_time_us=original_time,
                    optimized_time_us=optimized_time,
                    speedup=speedup,
                    is_slower=verdict is None and speedup <= 1.0 - self.min_effect,
                    verdict=verdict,
                    feedback_message=(
                        "Reference outputs and updated buffers verified for two calls "
                        "from restored initial buffers. "
                        + (
                            "Timing is forward only with fixed inputs (buffer restore and "
                            "cache flush run untimed)."
                            if interleaved
                            else "Timing is buffer restore plus forward."
                        )
                        + note
                        + self.flush_note
                    ),
                )
        except Exception as exc:
            return ComparisonResult(
                original_time_us=0.0,
                optimized_time_us=0.0,
                speedup=0.0,
                original_correct=False,
                optimized_correct=False,
                feedback_message=f"Reference workload validation failed: {exc}",
            )

    def _swapped_ratios(self, first, reference_code, a_code, b_code, spec_workload):
        """Per-round ``a/b`` speedups with the slot each arm is timed in cancelled.

        Which slot an arm is built and timed in is worth a few percent on its own. With
        r1 = a/b and r2 = b/a measured with the slots swapped, that bias multiplies both,
        and sqrt(r1 / r2) cancels it. *first* is the prepared (a, b) workload; the swapped
        one is built here. Returns ``(a_us, b_us, ratios)``.

        Every timed call reads the same input tensors. Two copies of one tensor can differ
        in speed by where their pages landed, and a copy per arm would put that difference
        on one arm; validation has already shown no arm writes its inputs.
        """
        swapped = ReferenceWorkload.prepare(
            self._compile_module,
            reference_code,
            b_code,
            a_code,
            self.device,
            self.rtol,
            self.atol,
            spec_workload,
        )
        workloads = [first, swapped]
        runs, inputs = [], None
        for w in workloads:
            try:
                call_a = w.prepare_call(w.original, inputs)
                inputs = call_a.inputs
                call_b = w.prepare_call(w.optimized, inputs)
                runs.append(
                    self.time_interleaved(
                        call_a, tuple(call_a.inputs), call_b, tuple(call_b.inputs)
                    )
                )
            finally:
                w.original.cpu()
                w.optimized.cpu()
        return combine_swapped(*runs)

    def _compile_module(self, kernel_code: str):
        """Compile Triton kernel module from source code.

        Writes kernel_code to a temp file, then imports it using
        ai_bench.utils.import_from_path (shared importlib helper).
        """
        try:
            # Create temp directory if needed
            if self._temp_dir is None:
                self._temp_dir = tempfile.mkdtemp(prefix="triton_opt_")

            # Generate unique module name
            self._module_counter += 1
            module_name = f"triton_kernel_{self._module_counter}"
            module_path = Path(self._temp_dir) / f"{module_name}.py"

            # Write kernel code to file
            with open(module_path, "w") as f:
                f.write(kernel_code)

            module = import_from_path(module_name, module_path)
            return module

        except Exception as e:
            logger.error(f"Compilation error: {e}")
            return None

    def _get_callable(
        self, module, kernel_name: str | None = None, init_args: list | None = None
    ) -> tuple[Callable | None, Any | None]:
        """
        Get callable from module.

        Supports both KernelBench-style (Model class with forward) and
        direct function access.

        Args:
            module: Compiled module
            kernel_name: Optional kernel function name
            init_args: Optional positional args for Model.__init__ (from spec inits)

        Returns:
            Tuple of (callable, model_instance or None)
        """
        # Try KernelBench-style Model class first (preferred)
        if hasattr(module, "Model"):
            model_class = module.Model
            try:
                # Priority 1: Use init_args from spec if provided
                if init_args:
                    model = model_class(*init_args)
                # Priority 2: Try get_init_inputs() convention
                elif hasattr(module, "get_init_inputs"):
                    init_args = module.get_init_inputs()
                    model = model_class(*init_args)
                # Priority 3: No-arg construction
                else:
                    model = model_class()

                if hasattr(model, "forward"):
                    return model.forward, model
            except Exception as e:
                logger.warning(f"Could not instantiate Model: {e}")
                import traceback

                logger.debug(traceback.format_exc())

        # Try direct function access if kernel_name provided
        if kernel_name and hasattr(module, kernel_name):
            fn = getattr(module, kernel_name)
            if callable(fn):
                return fn, None

        # Try to find any callable that looks like a kernel wrapper
        for name in dir(module):
            if name.startswith("_"):
                continue
            obj = getattr(module, name)
            if callable(obj) and not isinstance(obj, type):
                # Check if it's a wrapper function (not a kernel)
                if hasattr(obj, "__module__") and "triton" not in str(type(obj)):
                    return obj, None

        return None, None

    def _create_inputs(
        self,
        shapes: list[tuple[int, ...]],
        dtype=None,
        input_dtypes: list | None = None,
    ) -> list:
        """Create input tensors.

        When *input_dtypes* is given, each tensor gets its own dtype.
        Falls back to *dtype* (broadcast to all inputs) or float16.
        """
        if input_dtypes and len(input_dtypes) == len(shapes):
            return [
                make_rand_tensor(shape, dt, self.device)
                for shape, dt in zip(shapes, input_dtypes, strict=True)
            ]

        if dtype is None:
            dtype = torch.float16

        return [make_rand_tensor(shape, dtype, self.device) for shape in shapes]

    def __del__(self):
        """Cleanup temp directory."""
        if getattr(self, "_temp_dir", None) is not None:  # unset when __init__ raised
            import shutil

            try:
                shutil.rmtree(self._temp_dir)
            except Exception:
                pass


KernelExecutor = KernelBenchExecutor


def create_executor_tool(
    executor: KernelBenchExecutor,
    original_code: str,
    kernel_name: str | None = None,
    input_shapes: list[tuple[int, ...]] | None = None,
    flop: float | None = None,
    dtype=None,
    input_dtypes: list | None = None,
) -> Callable[[str], str]:
    """
    Create a tool function for the CoVeR agent.

    The tool takes optimized code and returns feedback about performance.
    This is used as a CoVeR tool to evaluate optimization attempts.

    Args:
        executor: KernelBenchExecutor instance
        original_code: Original kernel code for comparison
        kernel_name: Kernel function name (optional if using KernelBench Model format)
        input_shapes: Input tensor shapes
        flop: Number of floating-point operations
        dtype: Torch dtype for input tensors

    Returns:
        Tool function that takes optimized code and returns feedback
    """

    def execute_and_compare(optimized_code: str) -> str:
        """
        Execute optimized kernel and compare with original.

        Args:
            optimized_code: The optimized Triton kernel code to test

        Returns:
            Feedback message about performance and correctness
        """
        result = executor.compare_kernels(
            original_code=original_code,
            optimized_code=optimized_code,
            kernel_name=kernel_name,
            input_shapes=input_shapes,
            flop=flop,
            dtype=dtype,
            input_dtypes=input_dtypes,
        )

        return result.feedback_message

    return execute_and_compare
