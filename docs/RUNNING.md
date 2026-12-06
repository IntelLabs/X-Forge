# Running x-forge run: what to set

Practice for `x-forge run` on a real model, beyond the flags themselves
([REFERENCE.md](REFERENCE.md)). The steps and what each writes are in
[FRAMEWORK.md](FRAMEWORK.md); the command for each framework in
[frameworks/](frameworks/README.md).

## Before the run

- **Download the model first** when the run's node has no network (`HF_HUB_OFFLINE=1`): the
  weights, the tokenizer and any code the model ships (`auto_map`), for example
  `hf download <id>` on a node that has it.
- **Calibrate on the node, under the run's placement** (`x-forge calibrate`, then
  `--calibration`): the bounds and the roofline are put against what that device measured.

## What it optimizes

- **`--top` (default 3)** is how many kernels are optimized. `kernels.yaml` lists every kernel
  with its share of the time and its efficiency against its bound; one left out says `beyond
  --top N`. Raise `--top` until the kernels left out hold little time. `--min-gain` and
  `--at-roofline` still leave out the ones not worth it.
- **`--fuse`** looks for chains of ops one kernel could replace, after the kernels are
  optimized and before `--prove`; `--fuse-top` (default 2) is how many it optimizes. Without
  it, time spent between kernels (a norm before a GEMM, an activation after it) stays.
- **`--prove --prove-repeat N`**: N captures per arm. The spread, (max - min) / median, is
  reported from 2 on; take at least 5 for it to say much.

## Long runs

- **Agent steps.** One frontend agent session may run for `X_FORGE_AGENT_TIMEOUT` seconds
  (6 h). The prove step builds the framework's stack twice; a large kernel library built
  from source takes hours, so set it to fit that build.
- **Benchmarks.** A benchmark may take `X_FORGE_BENCHMARK_TIMEOUT` (default
  `EXTERNAL_TIMEOUT`, 1800 s) times its weighted shapes, as one budget, before it is stopped
  as hung; a host benchmark (`--external-benchmark`) gets the same. Raise it for a kernel
  that autotunes many configs or whose shapes are slow.
- **Resuming.** Run the same command on the same `-o` (FRAMEWORK.md, Resuming): the capture
  and every finished workspace are reused. Pass the same `--calibration` file again rather
  than calibrating anew: analyze runs again, and other figures can pick another shape
  as a kernel's representative, so a finished workspace is no longer the one it asks for.

## Prompts

`--prompt-file` prompts are slices of the file's text from its start: row *j* is tokens
*j x input-len* to *(j+1) x input-len*, the text repeated when it is shorter.

- **A general text model:** a corpus file is fine.
- **A model with its own input format** (a domain model, an instruction format): put one
  real request in the file, in the model's own template including its turn markers, and set
  `--input-len` to its exact token count (tokenized without special tokens), so every row
  is that whole request. Several requests work only when each has that same token count:
  rows are cut at fixed offsets, not at request boundaries.
  Prose prompts would measure the model on inputs it never sees.

## On a host (CPU)

- **Placement is the launcher's.** x-forge never binds threads or memory. Place the job
  yourself (for example `numactl` on one socket, one hardware thread per physical core), set
  the thread count, and say both in `--framework-note` so the capture agent runs the model
  the same way.
- **Restrict, don't pin, through the job's environment.** Restricting the job to a set of
  cores (`numactl --physcpubind`, `taskset`) carries to every process it starts. Pinning
  threads with `OMP_PROC_BIND` / `OMP_PLACES` in the job's environment does not: x-forge
  starts the engine in child processes (builds, benchmarks, scoring), and a child started
  from a parent whose OpenMP master is pinned inherits that one core, so its whole team runs
  there and every time it measures is one core's. The symptom is a process with many threads
  and about one CPU of usage (`ps -o nlwp,pcpu`).
- **Give the framework the CPU tuning guide's runtime settings**
  ([PyTorch tuning guide, CPU](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html#cpu-specific-optimizations)),
  so the baseline is the framework at its best. A caching allocator
  (`LD_PRELOAD=<libtcmalloc.so or libjemalloc.so>`) serves a framework's many per-op
  allocations without going to the OS each time, and Intel OpenMP (`libiomp5.so` first in
  `LD_PRELOAD`, `KMP_BLOCKTIME=1`) may help further. Both are safe in the job's environment:
  every process inherits them, the capture and both prove arms alike. Its affinity
  settings (`KMP_AFFINITY`, `GOMP_CPU_AFFINITY`) are pinning: not in the job's environment
  (above). Say what you set in `--framework-note`; the placement record lists it.
- **Keep an OpenMP team awake between calls** (`OMP_WAIT_POLICY=ACTIVE` in the job). Inside
  the model a kernel's threads go from one call to the next; timed on its own, with other
  work between samples, a sleeping team is woken on every call. For a decode-size call that
  wake-up can be many times the kernel, and the baseline check (the copy against the time
  the model recorded for it) refuses the kernel. The setting holds for the capture and both
  prove arms alike.
- **`X_FORGE_BASELINE_SLACK`** (1.5) is how much slower than in the model the baseline may
  run. Raise it only when the check fails on the smallest shapes while the others match the
  model: that is per-call cost, not another kernel. A baseline off at every shape is not the
  kernel the model ran.
