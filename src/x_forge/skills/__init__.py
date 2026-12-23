"""Skill CLI wrappers for x-forge-skill entry point.

Provides thin CLI access to core modules, used by Claude Code agent
and for standalone ad-hoc testing.

Usage:
    x-forge-skill analyze <pytorch_file>
    x-forge-skill validate <kernel_file|kernel_dir> [--dsl triton]
    x-forge-skill benchmark <baseline> <optimized> --spec <spec.yaml> [--builtin-benchmark] [--baseline-us N] [--kernel-name K --trial-id T]
    x-forge-skill trial {init|save|result|status|best|baseline-us|finalize} [args]
    x-forge-skill upstream {clone <repo> [--name N]|patch <kernel_name> [--kind K] [--notes TEXT]}
    x-forge-skill repos {known <framework>|clone <url> --repos <dir> [--ref R]}
    x-forge-skill profile <kernel_file> --spec <spec.yaml> [--tool auto|unitrace|vtune|perf] [--warmup 5] [--iters 20]
"""

import argparse
import os

from x_forge.frontend.abilities import KINDS


def _patch_scoring_args(pc) -> None:
    """The arguments ``patch check`` and ``patch score`` share."""
    pc.add_argument("dir", help="holds patch.json and generate.sh")
    pc.add_argument("--margin", type=float, default=0.1,
                    help="non-text output: how much worse than the native run's worst the "
                    "patched run's worst may be against a float32 reference, as a relative "
                    "squared error (for PSNR, 10*log10(1 + margin) dB)")  # fmt: skip
    pc.add_argument("--repos", required=True, help="the clones' directory (--kernel-repos)")
    pc.add_argument(
        "--framework-python", required=True, help="the unpatched framework's interpreter"
    )
    pc.add_argument(
        "--reference-python", default=None, help="GPU torch + transformers, if not that"
    )
    pc.add_argument("--model", required=True)
    pc.add_argument("--batch", type=int, required=True)
    pc.add_argument(
        "--input-len", type=int, help="prompt tokens; a model that returns tokens needs it"
    )
    pc.add_argument("--min-match", type=int, default=32, help="tokens scored per sequence")
    pc.add_argument("--tolerance", type=float, default=0.3,
                    help="nat a token may fall below transformers' best")  # fmt: skip
    pc.add_argument("--trust-remote-code", action="store_true")
    pc.add_argument(
        "--missing", choices=("model", "op", "ability"), default="op",
        help="what the capture found missing, which is what X_FORGE_NATIVE=1 runs: an "
        "architecture is referenced against the framework's generic diffusers backend, one "
        "op against the framework's own plain-torch path for it. Only the record's wording "
        "depends on those -- generate.sh builds the arm. `ability` is the one that changes "
        "the gate: a mode the framework never served has no path that could run it before, "
        "so there is nothing to compare against and X_FORGE_CONDITION=0 is judged instead "
        "-- the same run with the new input withheld, which must change the output",
    )  # fmt: skip
    pc.add_argument("--prompt-file", help="the run's prompt text (x-forge run --prompt-file)")
    pc.add_argument("--precision", default="bfloat16",
                    help="the float dtype scored first: the run's declared compute")  # fmt: skip
    pc.add_argument("--quantization", default=None,
                    help="the run's declared quantization: generate.sh runs again with "
                    "X_FORGE_QUANTIZATION set, and its tokens are scored and reported, "
                    "never gated")  # fmt: skip
    pc.add_argument("--steps", action="store_true",
                    help="report the engine's first forward step by step (generate.sh with "
                    "XF_DUMP) against the reference model's modules each step names, in float32; "
                    "never gated")  # fmt: skip
    pc.add_argument("--require-build", action="store_true",
                    help='patch.json must name a "build" script that builds $SRC into $VENV: '
                    "the run builds kernel trials of the repository with it")  # fmt: skip
    pc.add_argument("--quantized-gate", choices=["dequantized"], default=None,
                    help="with --quantization: gate the quantized tokens against the original "
                    "model holding the weights generate.sh's quantized run decodes to "
                    "($OUT/dequantized.json), scored in float32, rather than only reporting "
                    "them; for a framework that quantizes the weights itself")  # fmt: skip
    pc.add_argument(
        "--outputs", nargs="*", default=[], choices=KINDS,
        help="the output kinds the run asked for [--missing ability]: each must leave its "
        "artifact in $OUT (output.png, frames/ or output.mp4, output.wav, output.txt, mask.png "
        "or mask/), or the check fails. "
        "The comparisons skip a stage whose artifact is absent, so a port asked for sound "
        "that writes only frames would otherwise pass",
    )  # fmt: skip
    pc.add_argument(
        "--reference-arm", metavar="WHAT",
        help="[--missing ability] what generate.sh runs under X_FORGE_NATIVE=1 -- the model's "
        "own implementation or the framework's fallback, as the port found it. Given, the "
        "check also compares against it and records that as the strong check beside the "
        "weak one; not given, only the weak check runs",
    )  # fmt: skip
    pc.add_argument(
        "--baseline-mode", metavar="MODE", action="append", default=[],
        help="[--missing ability, with --reference-arm] a mode the framework already served, "
        "which this ability extends. Repeatable, best first: the check runs each in turn "
        "(generate.sh with X_FORGE_BASELINE=1 X_FORGE_BASELINE_MODE=<mode>) and takes the "
        "first that runs on both arms. The framework before the port (--framework-python) "
        "and the reference both run it, and the port may sit no further from the reference "
        "than the framework already does. None runs: the fixed limits alone decide",
    )  # fmt: skip
    pc.add_argument(
        "--timed-steps", type=int, metavar="N",
        help="[--missing ability] after both checks pass, time the port against the reference "
        "arm (and the served mode it extends, under the framework before the port): generate.sh "
        "with X_FORGE_TIMED=1 at N denoising steps -- the mode's own count -- the model loaded "
        "once, one warm-up and --timed-repeat timed requests. Recorded as check.json timing, "
        "not a gate. Not given: no timing",
    )  # fmt: skip
    pc.add_argument(
        "--check-repeat", type=int, default=3, metavar="N",
        help="[--missing ability] run the port, the reference and the baseline arms N times "
        "each: the spread of a reference's own runs is the run-to-run noise, which the compare "
        "and the baseline rule allow on top of the margin (default 3; 1: no repeats)",
    )  # fmt: skip
    for name in ("frames", "height", "width"):
        pc.add_argument(
            f"--{name}", type=int, metavar="N",
            help=f"[--missing ability] the {name} the user asked for: the port's output must "
            "have it (a difference below the model's grid step is a rounding). Not given: not "
            "checked",
        )  # fmt: skip
    pc.add_argument("--timed-repeat", type=int, default=2, metavar="N",
                    help="timed requests per arm after the warm-up (default 2)")  # fmt: skip
    pc.add_argument(
        "--reference-unavailable", metavar="WHY",
        help="why nothing could judge this patch, when nothing could: the number that "
        "stopped it (the memory the reference needs against the card's, the weight that is "
        "not published). Recorded with validated=false, so an unjudged patch cannot be read "
        "later as one that passed. A run that skips its reference without this says only "
        "that it was skipped",
    )  # fmt: skip
    pc.add_argument("--no-reference", action="store_true",
                    help="skip only the transformers comparison, keeping every other check: "
                    "the patch is a real diff that applies to a fresh clone, the patched "
                    "package imports from the patch, and the model runs to completion under "
                    "it. For a workload with no tokens to score -- an image or a video -- "
                    "where whether the output is right is a human judgement")  # fmt: skip


def main():
    from x_forge import load_env

    load_env()  # before the parser defaults and the tools read the environment
    parser = argparse.ArgumentParser(
        prog="x-forge-skill",
        description="X-Forge skill tools (used by Claude Code and standalone)",
    )
    subparsers = parser.add_subparsers(dest="skill", required=True)

    # -- analyze --
    p_analyze = subparsers.add_parser("analyze", help="AST-based PyTorch kernel analysis")
    p_analyze.add_argument("pytorch_file", help="Path to PyTorch reference file")

    # -- validate --
    p_validate = subparsers.add_parser("validate", help="Static kernel validation")
    p_validate.add_argument(
        "kernel_file", help="Path to the kernel: one source file, or a directory of them"
    )
    p_validate.add_argument(
        "--dsl", default="triton", choices=["triton", "sycl", "gluon", "cuda", "opencl", "cpp"]
    )
    p_validate.add_argument("--stage", default=None, help="Current optimization stage")
    p_validate.add_argument(
        "--external-validate",
        default=None,
        help="Host command to validate with instead (overrides EXTERNAL_VALIDATE)",
    )

    # -- benchmark --
    p_bench = subparsers.add_parser("benchmark", help="Correctness + performance comparison")
    p_bench.add_argument("baseline", help="Path to baseline kernel file")
    p_bench.add_argument("optimized", help="Path to optimized kernel file")
    p_bench.add_argument("--spec", "-s", default=None, help="YAML spec for shape-based inputs")
    p_bench.add_argument(
        "--reference",
        default=None,
        help="Semantic reference; without --spec, owns get_inputs() and get_init_inputs()",
    )
    p_bench.add_argument(
        "--variant", default=None, help="Spec variant (defaults to the spec's default_variant)"
    )
    p_bench.add_argument("--baseline-us", type=float, default=None, help="Cached baseline time")
    p_bench.add_argument(
        "--device",
        help="Target device (default: $X_FORGE_DEVICE, else the first device torch sees)",
    )
    p_bench.add_argument(
        "--dsl", default="triton", choices=["triton", "sycl", "gluon", "cuda", "opencl", "cpp"]
    )
    p_bench.add_argument("--triton-baseline", action="store_true", help="Baseline is Triton kernel")
    p_bench.add_argument(
        "--external-benchmark",
        default=None,
        help="Host command to benchmark with instead (overrides EXTERNAL_BENCHMARK)",
    )
    p_bench.add_argument("--kernel-name", default=None, help="Trial tree to record the result in")
    p_bench.add_argument(
        "--trial-id", default=None, help="Saved trial the optimized file is; records the result"
    )
    p_bench.add_argument("--trials-dir", default="./trials")
    p_bench.add_argument(
        "--builtin-benchmark",
        action="store_true",
        help=(
            "Measure with the built-in executor using a spec or reference input factories. "
            "Required when no host benchmark command is configured "
            "(or X_FORGE_BUILTIN_BENCHMARK=1)"
        ),
    )

    # -- trial --
    p_trial = subparsers.add_parser("trial", help="Trial tree management")
    trial_sub = p_trial.add_subparsers(dest="trial_command", required=True)

    t_init = trial_sub.add_parser("init")
    t_init.add_argument("kernel_name")
    t_init.add_argument("baseline_file")
    t_init.add_argument("--triton-baseline", action="store_true")
    t_init.add_argument(
        "--require-profiles",
        nargs="+",
        choices=["ComputeBasic", "EuStallSampling", "VTune", "perf stat", "perf record"],
        help="Profile groups every correct trial must attempt before the next save or finalize",
    )
    t_init.add_argument(
        "--require-plan",
        action="store_true",
        help="Refuse every trial save until a plan is written with `trial plan`",
    )
    t_init.add_argument("--trials-dir", default="./trials")

    t_save = trial_sub.add_parser("save")
    t_save.add_argument("kernel_name")
    t_save.add_argument(
        "trial_file",
        help="The trial: one source file, or a directory holding all of its sources",
    )
    t_save.add_argument("--parent", default=None)
    t_save.add_argument("--strategy", default="")
    t_save.add_argument("--plan-item", default=None, help="The plan item this trial implements")
    t_save.add_argument(
        "--tuning",
        action="store_true",
        help="A parameter or a local rewrite of what is there, not a plan item",
    )
    t_save.add_argument("--trials-dir", default="./trials")

    t_plan = trial_sub.add_parser(
        "plan", help="Add items to the optimization plan, or show it with the trials of each item"
    )
    t_plan.add_argument("kernel_name")
    t_plan.add_argument(
        "--item",
        action="append",
        default=[],
        metavar='"ID: STEP"',
        help="One plan item; repeat for several. A known ID's step is replaced",
    )
    t_plan.add_argument("--trials-dir", default="./trials")

    t_result = trial_sub.add_parser("result")
    t_result.add_argument("kernel_name")
    t_result.add_argument("trial_id")
    t_result.add_argument("--validation", choices=["pass", "fail"])
    t_result.add_argument("--correctness", choices=["pass", "fail"])
    t_result.add_argument("--speedup", type=float)
    t_result.add_argument("--baseline-us", type=float)
    # Neutral name; the Triton spelling stays an alias because SYCL, CUDA and
    # Gluon trials record the same field. The on-disk key is unchanged.
    t_result.add_argument("--kernel-us", "--triton-us", type=float, dest="kernel_us")
    # The gate a host named when it withheld `--speedup`. Recorded so the tree says why
    # a trial carries no ratio; a trial with both times and no ratio ranks at parity
    # whether or not the gate was named, so this is a record, not a control.
    t_result.add_argument("--verdict")
    t_result.add_argument("--trials-dir", default="./trials")

    t_status = trial_sub.add_parser("status")
    t_status.add_argument("kernel_name")
    t_status.add_argument("--trials-dir", default="./trials")

    t_best = trial_sub.add_parser("best")
    t_best.add_argument("kernel_name")
    t_best.add_argument("--trials-dir", default="./trials")

    t_baseline = trial_sub.add_parser("baseline-us")
    t_baseline.add_argument("kernel_name")
    t_baseline.add_argument("--trials-dir", default="./trials")

    t_finalize = trial_sub.add_parser("finalize")
    t_finalize.add_argument("kernel_name")
    t_finalize.add_argument("output_file")
    t_finalize.add_argument(
        "--require-measured",
        action="store_true",
        help="Only consider trials whose results `benchmark --trial-id` recorded",
    )
    t_finalize.add_argument("--trials-dir", default="./trials")

    # -- profile --
    p_profile = subparsers.add_parser("profile", help="Hardware counter profiling (GPU or host)")
    p_profile.add_argument("kernel_file", help="Path to kernel file")
    p_profile.add_argument(
        "--spec",
        "-s",
        default=None,
        help="YAML spec file; with --reference, its variant supplies dims, dtype and tolerances",
    )
    p_profile.add_argument(
        "--reference",
        default=None,
        help="Immutable reference defining input factories and state validation",
    )
    p_profile.add_argument("--variant", default=None)
    p_profile.add_argument("--warmup", type=int, default=5)
    p_profile.add_argument("--iters", type=int, default=20)
    p_profile.add_argument(
        "--tool",
        choices=["auto", "unitrace", "vtune", "perf"],
        default="auto",
        help="Profiler backend. On a GPU, auto tries unitrace ComputeBasic first, then VTune; "
        "on the host, perf if found, else VTune. Hardware counters require device/driver "
        "support and permissions.",
    )
    p_profile.add_argument("--unitrace-bin", default=os.environ.get("UNITRACE_BIN", "unitrace"))
    p_profile.add_argument(
        "--metric-group",
        choices=["ComputeBasic", "EuStallSampling", "all"],
        default="ComputeBasic",
        help="Unitrace collection mode; all collects utilization and EU stalls in separate sequential runs",
    )
    p_profile.add_argument(
        "--sampling-interval-us",
        type=int,
        default=int(os.environ.get("X_FORGE_SAMPLING_INTERVAL_US", 25)),
        help="Unitrace sampling interval in microseconds. The tool's own default of 50 is "
        "longer than most kernels here, so most launches are never sampled and the "
        "utilization reads near zero with a [partial_samples] warning; below about 25 "
        "unitrace stops partway and returns no records at all, with exit 0. 25 is what "
        "`capture run` uses (env X_FORGE_SAMPLING_INTERVAL_US)",
    )
    p_profile.add_argument(
        "--assembly",
        action="store_true",
        help="Capture IGC shader dumps with unitrace (disables persistent JIT caches for collection)",
    )
    p_profile.add_argument(
        "--parent-profile",
        default=None,
        help="Retained unitrace artifact directory to compare kernel resources against",
    )
    p_profile.add_argument("--vtune-bin", default="vtune")
    p_profile.add_argument(
        "--device",
        help="Target device (default: $X_FORGE_DEVICE, else the first device torch sees)",
    )
    p_profile.add_argument(
        "--analysis",
        default=None,
        help="On the host: for perf, stat (default), record or all; for VTune, the analysis "
        "to collect (vtune -help collect lists them; default hotspots)",
    )
    p_profile.add_argument("--perf-bin", default=os.environ.get("PERF_BIN", "perf"))
    p_profile.add_argument(
        "--events",
        action="append",
        help="Host, perf: an event spec to count or sample, passed to perf -e as given "
        "(perf list names them; default: perf's own set). Repeat the flag for specs perf "
        "should try separately: one it refuses is reported as unmeasured, the rest collected",
    )
    p_profile.add_argument(
        "--metrics",
        action="append",
        help="Host, perf stat: a metric or metric-group spec passed to perf -M as given "
        "(perf list metric); repeat the flag as for --events",
    )
    p_profile.add_argument(
        "--system-wide",
        action="store_true",
        help="Host, perf: count every process on the CPUs (perf -a); needed for uncore events",
    )
    p_profile.add_argument(
        "--collector-arg",
        dest="collector_args",
        action="append",
        help="Host: one more argument passed to the collector as given (repeatable), e.g. "
        "--collector-arg=--per-node for perf, --collector-arg=-knob for VTune",
    )
    p_profile.add_argument(
        "--window",
        choices=["each", "all"],
        default=None,
        help="Host: one window over all timed calls (default), or each timed forward in its "
        "own window; while the collector handles a start or stop, an idle thread pool may "
        "spin and be counted, and the report gives both spans",
    )
    p_profile.add_argument(
        "--top", type=int, default=15, help="Host: rows of each hotspot table to print"
    )
    p_profile.add_argument(
        "--kernel-name", default=None, help="Trial tree to record the attempt in"
    )
    p_profile.add_argument("--trial-id", default=None, help="Saved trial this kernel file is")
    p_profile.add_argument("--trials-dir", default="./trials")

    # -- upstream --
    p_up = subparsers.add_parser("upstream", help="Port a finalized winner back as a patch")
    up_sub = p_up.add_subparsers(dest="upstream_command", required=True)
    u_clone = up_sub.add_parser("clone", help="Private shared clone into upstream/")
    u_clone.add_argument("repo")
    u_clone.add_argument("--name", default=None, help="Clone into upstream-<name>/ instead")
    u_clone.add_argument("--rev", default=None, help="Base commit (default: the repo's HEAD)")
    u_patch = up_sub.add_parser("patch", help="Write and verify output/upstream.patch")
    u_patch.add_argument("kernel_name")
    u_patch.add_argument("--kind", choices=["upstream", "serving-only"], default="upstream")
    u_patch.add_argument("--notes", default="", help="What the patch changes and why")
    u_patch.add_argument(
        "--stack", default="", help='your stack check verdict: "PASS|FAIL <evidence>"'
    )
    u_patch.add_argument("--trials-dir", default="./trials")

    # -- capture --
    p_cap = subparsers.add_parser("capture", help="Run a launcher under the instruments; check it")
    cap_sub = p_cap.add_subparsers(dest="capture_command", required=True)
    c_run = cap_sub.add_parser(
        "run", help="Launcher -> raw/ (its trace, unitrace kernels, counters)"
    )
    c_run.add_argument("launcher", help="executable that runs one profiled batch into $RAW_DIR")
    c_run.add_argument("-o", "--raw", required=True, help="raw/ directory to write")
    c_run.add_argument("--unitrace", default=os.environ.get("UNITRACE_BIN", "unitrace"))
    c_run.add_argument("--timeline-only", action="store_true",
                       help="on a host: the launcher's timeline alone, no perf pass -- a "
                       "capture read for its node times, not for the code they ran")  # fmt: skip
    c_run.add_argument("--device", default=os.environ.get("X_FORGE_DEVICE"),
                       help="the run's device (default $X_FORGE_DEVICE); cpu: the launcher's "
                       "HostTimeline times the nodes and perf names their code")  # fmt: skip
    c_run.add_argument("--perf-bin", default=os.environ.get("PERF_BIN", "perf"),
                       help="perf on a host (env PERF_BIN)")  # fmt: skip
    c_run.add_argument("--collector-arg", dest="collector_args", action="append", default=[],
                       help="one more option for `perf record` on a host, as perf spells it")  # fmt: skip
    c_run.add_argument("--sampling-interval", type=int,
                       default=int(os.environ.get("X_FORGE_SAMPLING_INTERVAL_US", 25)),
                       help="unitrace metric sampling interval in us (default 25, env "
                       "X_FORGE_SAMPLING_INTERVAL_US). Too coarse and every kernel shorter "
                       "than a tick goes unsampled; too fine and unitrace stops partway and "
                       "returns no records at all with exit 0")  # fmt: skip
    c_run.add_argument("--trace-steps", type=int,
                       default=int(os.environ.get("X_FORGE_TRACE_STEPS", 2)),
                       help="how many of whatever the workload repeats -- denoising steps, "
                       "decode steps -- the unitrace pass runs in place of the full count; 0 "
                       "runs the same work as the timed pass. The timed pass is never "
                       "shortened: it keeps the whole workload, its trace and its output, and "
                       "it is the measurement. The shortened pass only names kernels and "
                       "reads counters, and two repetitions name every kernel the full run "
                       "has, because the run is still complete end to end -- a 2-step "
                       "generation still encodes the prompt and decodes the image. unitrace "
                       "puts a timing event on every launch and the driver's supply of them "
                       "is finite, so a long workload can exhaust it mid-run and lose the "
                       "whole pass. A launcher that does not read "
                       "the variable keeps running the full workload, and `capture run` says "
                       "so (env X_FORGE_TRACE_STEPS)")  # fmt: skip
    c_parse = cap_sub.add_parser("parse", help="raw/ -> capture.json, checked against unitrace")
    c_parse.add_argument("raw", help="raw/ directory capture run wrote")
    c_parse.add_argument("-o", "--output", required=True, help="capture.json to write")
    c_parse.add_argument("--names", default=None, help="names.json to apply")
    c_parse.add_argument("--min-known", type=float, default=90.0,
                         help="least %% of op time that must be in kernels unitrace saw")  # fmt: skip

    # -- patch --
    p_patch = subparsers.add_parser("patch", help="Gate a patch that makes a framework run a model")
    patch_sub = p_patch.add_subparsers(dest="patch_command", required=True)
    pc = patch_sub.add_parser(
        "check", help="git diff, fresh apply, import, tokens scored by transformers"
    )
    ps = patch_sub.add_parser(
        "score", help="check's token scoring alone, generate.sh under another interpreter"
    )
    ps.add_argument("--python", required=True,
                    help="the interpreter generate.sh runs under, in place of patch.json's")  # fmt: skip
    ps.add_argument("--out", required=True, help="where the record is written")
    for sub in (pc, ps):
        _patch_scoring_args(sub)
    pi = patch_sub.add_parser(
        "inspect", help="where two arms' saved outputs differ, and whether it has a shape"
    )
    pi.add_argument("--port", action="append", required=True,
                    help="the port's output folder ($OUT); repeat for repeats, first compared")  # fmt: skip
    pi.add_argument("--reference", action="append", required=True,
                    help="the reference arm's output folder; repeatable like --port")  # fmt: skip
    pi.add_argument("-o", "--out", required=True, help="the folder summary.json and sheets go to")
    pi.add_argument("--check", help="a check.json whose stage verdicts are copied beside")

    # -- inmodel --
    p_in = subparsers.add_parser(
        "inmodel",
        help="A kernel trial built into the run's engine, its kernel checked and timed "
        "there on its own",
    )
    p_in.add_argument("--run-dir", required=True, help="the x-forge run's directory")
    p_in.add_argument("--repo", required=True, help="the kernel's repository, the stack built it")
    p_in.add_argument("--trial", required=True, help="a directory of repository files")
    p_in.add_argument(
        "--baseline", help="test_kernels/<kernel>/: the repository's files as they are"
    )
    p_in.add_argument("--record", help="records/<kernel>.json: each variant's captured workload")
    p_in.add_argument("--variant", help="the spec variant answered")
    p_in.add_argument("--spec", help="the kernel's spec: each variant's shape and tolerance")
    p_in.add_argument("--workspace", default=".", help="where measurements are kept")
    p_in.add_argument("--profile", action="store_true",
                      help="the trial's kernel on its own under perf at the spec's weighted "
                      "shapes: per symbol its events and instructions per cycle, per shape its "
                      "time per call")  # fmt: skip
    p_in.add_argument("--kernel", help="the kernel's symbol, listed first in a profile")
    p_in.add_argument("--build-only", action="store_true",
                      help="validate: the trial builds and the repository's tests pass")  # fmt: skip

    # -- bound --
    p_bound = subparsers.add_parser("bound", help="Each workload's efficiency against its bound")
    p_bound.add_argument("capture", help="capture.json")
    p_bound.add_argument("--calibration", default=None, help="x-forge calibrate output")
    p_bound.add_argument("--min-share", type=float, default=0.005, help="smallest share listed")
    p_bound.add_argument("--json", action="store_true", help="rows as JSON")
    p_bound.add_argument("--names", default=None, help="a draft names.json to apply first")
    p_bound.add_argument("--ops", default=None, help="the namer's ops.json: validate --names")
    p_bound.add_argument("--repos", default=None, help="the kernel repos --names refers to")

    # -- inputs --
    p_inputs = subparsers.add_parser("inputs", help="Gate the shapes and weights trials use")
    inputs_sub = p_inputs.add_subparsers(dest="inputs_command", required=True)
    ic = inputs_sub.add_parser("check", help="each chosen shape captured, weights sum to 1")
    ic.add_argument("inputs", help="inputs.json: {kernel: {shapes, why}}")
    ic.add_argument("--manifest", required=True, help="kernels.yaml")

    # -- repos --
    p_repos = subparsers.add_parser("repos", help="Find and clone a framework's kernel repos")
    repos_sub = p_repos.add_subparsers(dest="repos_command", required=True)
    rk = repos_sub.add_parser("known", help="the repositories the docs list for a framework")
    rk.add_argument("framework")
    rc = repos_sub.add_parser("clone", help="a full clone into the kernel repos' directory")
    rc.add_argument("url")
    rc.add_argument("--repos", required=True, help="the kernel repos' directory")
    rc.add_argument("--ref", help="tag, branch or commit (default: the default branch)")
    rc.add_argument("--name", help="directory name (default: the repository's)")

    # -- abilities --
    p_ab = subparsers.add_parser("abilities", help="Gate the mode names of a sweep answer")
    ab_sub = p_ab.add_subparsers(dest="abilities_command", required=True)
    abc = ab_sub.add_parser("check", help="each mode named <module>:<Symbol>[arg=value], in code")
    abc.add_argument("answer", help="abilities.json")
    abc.add_argument("--root", action="append", default=[],
                     help="a tree the modules are in (reference, target). Repeatable")  # fmt: skip
    abc.add_argument("--python", help="the framework's interpreter: its site-packages is a root")

    # -- fuse --
    p_fuse = subparsers.add_parser("fuse", help="Gate the fusions proposed after optimizing")
    fuse_sub = p_fuse.add_subparsers(dest="fuse_command", required=True)
    fc = fuse_sub.add_parser("check", help="ops captured, reference fits the anchor, ranked")
    fc.add_argument("fusions", help="fusions.json: {fusions: [{name, repo, dsl, ops, ...}]}")
    fc.add_argument("--capture", required=True, help="capture.json")
    fc.add_argument("--results", help="results/summary.json of the kernels optimized before")

    args = parser.parse_args()

    if args.skill == "analyze":
        from x_forge.skills.analyze import run
    elif args.skill == "validate":
        from x_forge.skills.validate import run
    elif args.skill == "benchmark":
        from x_forge.skills.benchmark import run
    elif args.skill == "trial":
        from x_forge.skills.trial import run
    elif args.skill == "profile":
        import sys

        from x_forge.config import noise_band

        try:  # its executor reads the band: refused here, with the variable named
            noise_band()
        except ValueError as exc:
            print(f"profile: {exc}", file=sys.stderr)
            return 2
        from x_forge.skills.profile import run
    elif args.skill == "upstream":
        from x_forge.skills.upstream import run
    elif args.skill == "capture":
        from x_forge.skills.capture import run
    elif args.skill == "bound":
        from x_forge.skills.bound import run
    elif args.skill == "patch" and getattr(args, "patch_command", None) == "inspect":
        from x_forge.frontend.inspect_arms import run
    elif args.skill == "patch":
        from x_forge.skills.patch import run
    elif args.skill == "inputs":
        from x_forge.skills.inputs import run
    elif args.skill == "repos":
        from x_forge.skills.repos import run
    elif args.skill == "fuse":
        from x_forge.skills.fuse import run
    elif args.skill == "inmodel":
        from x_forge.frontend.inmodel import run
    elif args.skill == "abilities":
        from x_forge.skills.abilities import run

    # A tool's verdict is its exit code: a failed check must not exit 0.
    return run(args)


if __name__ == "__main__":
    main()
