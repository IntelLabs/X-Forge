# Optimizing one kernel

`x-forge` takes one kernel, or a PyTorch op with no kernel yet, and returns an optimized
kernel or a patch against the repository the kernel came from. Every flag and environment
variable named below is in [REFERENCE.md](REFERENCE.md).

```bash
x-forge -i kernel.py -s kernel.yaml -o kernel_optimized.py
x-forge -i kernel.py -s kernel.yaml --engine claude --workspace ws/kernel --auto-launch
```

## Inputs

| Input | Flag | What it is |
|---|---|---|
| Kernel file | `-i` | A file with the target DSL's suffix (`.py` for `triton`, `gluon` and `opencl`, `.cpp` for `sycl`, `.cu` for `cuda`) is the **baseline**. A file with any other suffix is the **reference**, and a workspace engine writes the kernel |
| Reference | `--reference` | The semantic reference the kernel must match. Without it, `<stem>_pytorch.py` beside a baseline `-i` is used when it exists |
| Spec | `-s` | Shapes, dtypes, tolerances and FLOP of each benchmark variant |
| Name | `-n` | The kernel's name; with `--kernel-repo`, the op's name as the repository registers or calls it |

With a `.py` DSL a PyTorch file passed with `-i` is the baseline, so pass a reference with
`--reference`. `-i` is not needed with `--kernel-repo` and a workspace engine. A host project can take over
building, validation and timing ([REFERENCE.md](REFERENCE.md#host-integration)).

### The kernel file

A kernel file defines `class Model(torch.nn.Module)` whose `forward` takes the spec's
inputs in order, launches the kernel and returns the output tensor(s). Arguments of
`__init__` come from the spec's `inits`. A `Model` may define
`get_example_inputs(self, input_shapes, device)` to build inputs that random tensors of the
spec's shapes cannot be (sorted indices, rows that sum to one).

```python
class Model(torch.nn.Module):
    def __init__(self, D_HEAD: int):
        super().__init__()
        self.sm_scale = 1.0 / D_HEAD**0.5

    def forward(self, Q, K, V):
        out = torch.empty_like(Q)
        grid = (triton.cdiv(Q.shape[2], 128), Q.shape[0] * Q.shape[1])
        attn_fwd[grid](Q, K, V, out, self.sm_scale, BLOCK_M=128)
        return out
```

### The reference file

A reference is a PyTorch file with a `Model`, `get_inputs()` and optionally
`get_init_inputs()`. When the spec declares no `inputs:` (or there is no spec), these
functions build the workload, taking the variant's `dims` as keyword arguments; a dim
neither takes is an error. Baseline and trial are then built with the reference's init
arguments and state dict and compared on outputs and registered buffers. An op that writes
rows in a nondeterministic order may define `canonicalize` on the reference; it runs on
every arm's output before the comparison, untimed. When the spec declares `inputs:`, the
inputs are random tensors at its shapes.

### The spec

```yaml
inputs:
  Q: {shape: [B, H, S, D], dtype: bfloat16}
  K: {shape: [B, H, S, D], dtype: bfloat16}
  V: {shape: [B, H, S, D], dtype: bfloat16}
inits:
  - D_HEAD: D
default_variant: bench-gpu
bench-gpu:
  - params: [Q, K, V]
    dims: {B: 4, H: 32, S: 4096, D: 128}
    flop: "4*B*H*S*S*D"
    bytes: "2*4*B*H*S*D"
    rtol: 1.0e-2
    atol: 1.0e-2
bench-gpu-1:
  - params: [Q, K, V]
    dims: {B: 1, H: 32, S: 512, D: 128}
    flop: "4*B*H*S*S*D"
weights: {bench-gpu: 0.8, bench-gpu-1: 0.2}
captured_us: {bench-gpu: 812.0, bench-gpu-1: 41.5}
```

| Key | Meaning |
|---|---|
| `inputs` | Each input's `shape` (dimension names) and `dtype`. Optional when a reference builds the inputs |
| `inits` | `Model.__init__` arguments in order, each `{name: DIM}`; the value is a dim of the variant or a literal |
| `ci`, `bench-gpu`, `bench-xpu`, `bench-cpu` | Variants. Any other key holding a list is a variant too (`bench-gpu-1`, `decode`) |
| `default_variant` | The variant used when `--variant` is not given |
| `weights` | `{variant: weight}`, summing to 1: the shapes a trial is scored on together, each by its share of the kernel's time |
| `captured_us` | `{variant: us}`: the kernel's device time per call at that shape, as the model ran it. The frontend writes it; see the benchmark gate below |

A variant entry has `params` (input names), `dims` (values of the dimension names),
optional `dtype` (overrides the inputs' dtype), `flop` and `bytes` (Python expressions of
the dims) and `rtol` / `atol`. The dspy engine takes tolerances from `--rtol` / `--atol`,
then the variant, then `CORRECTNESS_RTOL` / `CORRECTNESS_ATOL`; `benchmark` from the variant.

The variant run is `--variant`, else the spec's `default_variant`, else `bench-gpu`
(`bench-xpu` for `--dsl sycl`).

## Engines

| Engine | What runs | Notes |
|---|---|---|
| `dspy` (default) | A DSPy pipeline: analysis, a stage plan, one optimizer agent per stage with compile, run and compare feedback (`AGENT_STRATEGY`, `AGENT_MAX_ITERATIONS`) | The only engine that reads `--stages` and `--no-correctness`; loads the knowledge base with `KNOWLEDGE_BASE_ENABLED` |
| `claude` | Generates an agent workspace and, with `--auto-launch`, runs `claude -p "/optimize-kernel <name>"` in it | Without `--auto-launch` it prints the command to run yourself |
| `codex` | The same workspace, with `AGENTS.md` and `.codex/agents/` made from it, run by `codex exec` | `--auto-launch` as for `claude` |
| `copilot` | The same workspace with `AGENTS.md`, run by the GitHub Copilot CLI (`copilot -p --autopilot`) | `--auto-launch` as for `claude` |
| `dspy-agent` | The same workspace, driven by a DSPy tool-calling agent | Always runs; the knowledge base of its DSL and device is inlined into its instructions |

`claude`, `codex`, `copilot` and `dspy-agent` are the workspace engines. The LLM settings
(`LLM_MODEL`, `OPENAI_API_BASE`, `OPENAI_API_KEY`) reach the agent CLIs as their own
variables ([REFERENCE.md](REFERENCE.md#set-by-x-forge-for-the-programs-it-starts)).

`copilot` needs the [GitHub Copilot CLI](https://docs.github.com/en/copilot/how-tos/copilot-cli)
on `PATH` and an account with Copilot access: run `copilot login` once, or set
`COPILOT_GITHUB_TOKEN`. No OpenAI or Anthropic key is used and `LLM_MODEL` is ignored; choose the
model with `X_FORGE_COPILOT_MODEL` (default: the account's). Organization policy
(model availability, MCP, data handling) applies as it does to `copilot` itself.
Example: `x-forge --engine copilot --auto-launch --input k.py --workspace ws`.
A session is bounded by `X_FORGE_AGENT_TIMEOUT` (default 6 h; `claude` and `codex` kernel sessions are bounded only when it is set) and, if it fails rather than stops,
resumed up to `X_FORGE_COPILOT_RETRIES` times (default 2); a refused login is not retried. The
premium requests and durations it used are printed and kept in `<workspace>/usage.json`.
`tests/test_copilot_integration.py` runs the whole path on a GPU host (`X_FORGE_COPILOT_INTEGRATION=1`).

Why the CLI and not the [Copilot SDK](https://github.com/github/copilot-sdk): the SDK drives that
same CLI over JSON-RPC, so it would add a dependency to the core and a second process protocol
for what `copilot -p --output-format json` already gives every workspace engine here: headless
runs, session ids to resume, a JSONL event log and the user's own sign-in and policy.

The session hands mechanical work to helper agents: `tool-runner` runs `x-forge-skill`
and reports its output and profiles. They run on the session's model unless `LLM_FAST_MODEL`
names a cheaper one, served by the same endpoint and named like `LLM_MODEL`:

```sh
# .env
LLM_MODEL=openai/<main model>
LLM_FAST_MODEL=openai/<a smaller model>
```

Each CLI gets it in its own form (claude: the agent's `model:`, codex: `model` in
`.codex/agents/<name>.toml`). A weaker model reads profiles less well, so `tool-runner`'s
summaries get thinner; the session itself always runs on `LLM_MODEL`.

A `dspy-agent` session that submits is resumed until `--max-trials` trials are saved or the
search has plateaued: 3 trials in a row after the best one, none faster, at least one of
them not built on the best trial. Variations of the best trial alone (a schedule, a tile
size, a thread count) are one branch running out, not a plateau, and the session is resumed
to try an untried structural idea. While a plan item is open (no trial, not benchmarked,
failing, or slower than the trial it started from), the session is resumed with those
items named, plateau or not. It is not resumed after a verdict CLAUDE.md answers
with "STOP and report" (`BAD_CONFIGURATION`, `NO_BENCHMARK_CONFIGURED`, `NO_CALIBRATION`,
`EXTERNAL_ERROR`), nor when the previous resume saved no trial. An empty completion from
the model is asked again a few times before it ends the session; when the provider's
content filter blocked it, the history the model sees is shrunk first, and stays shrunk.

A workspace holds:

```
CLAUDE.md, config.yaml          the workflow and its settings (AGENTS.md for codex)
.claude/commands/optimize-kernel.md
.claude/agents/                 tool-runner (on LLM_FAST_MODEL when set); kernel-locator and
                                port-back with --kernel-repo; workload-inspector with
                                --dataset-record
test_kernels/<name><ext>        the baseline
test_kernels/<name>_pytorch.py  the reference, when there is one
test_kernels/<name>.yaml        the spec
knowledge_base -> ...           a link to the repository's knowledge base
trials/<name>/                  the trial tree
output/                         the winner, and with --kernel-repo the patch
claude-session.log              the headless session's output (agent-session.log for dspy-agent)
```

## DSLs and their stages

`--stages` (dspy engine) picks stages by name; the plan is filtered to those the DSL
supports (`src/x_forge/dsl_registry.py`). An unknown name is skipped with a warning.

| Stage | What it does | triton | gluon | sycl | opencl | cuda |
|---|---|---|---|---|---|---|
| `analysis` | Finds the issues; always first | yes | yes | yes | yes | yes |
| `algorithmic` | Mathematical rewrites: common subexpressions, reassociation, tree reductions | yes | yes | yes | yes | yes |
| `dtype_fix` | Accumulator precision, float64 removal, needless casts | yes | yes | yes | yes | yes |
| `fusion` | Fuses launches and elementwise or reduction chains | yes | yes | yes | yes | yes |
| `memory_access` | Coalescing, inner-loop transposes, register pressure | yes | yes | yes | yes | yes |
| `tensor_descriptors` | Pointer arithmetic and block pointers to `tl.make_tensor_descriptor` (`block_pointers` is an alias) | yes | | | | |
| `persistent_kernel` | Persistent-kernel scheduling | yes | | | | yes |
| `device_specific` | Tile sizes, warps, swizzling for the device | yes | yes | yes | yes | yes |
| `autotuning` | Adds or widens `@triton.autotune` configurations | yes | yes | | | yes |
| `discovery` | Optimizations no other stage covers | yes | yes | yes | yes | yes |

An OpenCL kernel is a Python file holding the OpenCL C source as a string, built and
launched through `x_forge.opencl`. Adding a DSL: [DSL.md](DSL.md).

## Trials and the benchmark gate

In a workspace, the session first writes a plan (`x-forge-skill trial plan`): one item per
step of each knowledge-base entry that fits the kernel, most promising first. It then
saves each attempt as a trial (`x-forge-skill trial save`), naming the plan item it
implements or marking it `--tuning`; only two tuning trials are saved while a plan item
is open. An item is done once one of its trials is at least as fast as the trial the item
started from (a revision built on a slower trial of the item is compared with that); a
slower item stays open and is revised (a lane step that `omp simd` did not speed up is
rewritten with intrinsics first) until it is, or until three correct trials rule it out;
failed builds do not count. It measures each trial with `x-forge-skill benchmark --trial-id`, which
records the result in the tree. `trial finalize --require-measured` keeps only results
the tool recorded.

- `benchmark` measures with the host's command (`--external-benchmark`) or, when asked by
  name, with the built-in executor (`--builtin-benchmark`, which the workspace adds when no
  host command is set). With neither it fails with `VERDICT: NO_BENCHMARK_CONFIGURED`.
- The first passing benchmark pins the tree to its variant; a recorded benchmark on
  another variant is refused.
- Two times closer than `BENCHMARK_MIN_EFFECT` count as equal (`speedup=none`,
  `VERDICT: INDISTINGUISHABLE`). Parity is finalized; a regression never is.
- **Weighted shapes.** With `weights` in the spec, `benchmark` without `--variant` runs
  every weighted variant and reports one result. Every shape must pass. A shape measured
  slower makes the trial a regression at that shape's ratio (`VERDICT: SLOWER_ON`),
  whatever the others gain. Otherwise the result is the time-weighted total,
  `1 / sum(weight / ratio)`, where a shape too close to call counts as 1. Weights are
  divided by their sum; a negative or non-finite weight, or a zero sum, fails. `--baseline-us`
  is refused, since each shape's baseline is timed afresh.
- **Baseline against captured time.** For every shape run, weighted or one `--variant`,
  when `captured_us` names it and the baseline runs there more than `X_FORGE_BASELINE_SLACK` times
  slower than the captured time, `benchmark` fails with
  `VERDICT: BASELINE_NOT_CAPTURED_KERNEL` and prints both times. The baseline is then not
  the kernel the model ran, and every trial would be scored against the wrong thing; make
  the baseline run that kernel, through the library's own call where part of it cannot be
  built from source. The capture timed the kernel alone, while the built-in timer's time
  also holds the timer's own cost: when the baseline as read is over the allowance,
  `benchmark` measures that cost (`Timer floor:`: on a device, one 1-element kernel's
  reading less what each further one adds; on the host, a call that runs nothing) and takes
  it off before comparing. A floor it cannot measure is said, and none is taken off. A
  cached baseline (`--baseline-us`) is compared with the floor recorded with it in its trial
  tree, never with one measured later; without one, it is compared as read. An external
  benchmark reports its times without a floor: its baseline is compared as reported, and a
  refusal says the floor was not measured.

The dspy engine has no trial session: each stage's optimizer retries on compile, run and
compare feedback, the kernel is re-analyzed after each stage, and the final kernel is
measured against the original.

## What decides correctness

Every run has one oracle, decided by the flags. A trial that disagrees with it is wrong.
The table is for the workspace engines. The dspy engine compares each stage's output with
the kernel the stage started from; it reads the reference only in analysis.

| You have | Oracle | Flags (plus `--engine claude\|codex\|dspy-agent --dsl <dsl> --workspace <ws>`) |
|---|---|---|
| A PyTorch op, no kernel (`sycl`, `cuda`: a `.py` DSL takes `op.py` as the baseline) | the op, written to `test_kernels/<name>_pytorch.py`; the session writes the kernel | `-i op.py -n <name> -s spec.yaml` |
| A kernel and a reference | the reference: baseline and every trial must match it | `-i kernel.cpp --reference ref.py -n <name> -s spec.yaml` |
| A kernel, no reference | the input kernel: trials must match its outputs | `-i kernel.cpp -n <name> -s spec.yaml` |
| A kernel in another repository, no reference | the copy of the repository's kernel | `--kernel-repo <repo> -n <name> -s spec.yaml` |
| A kernel in another repository and a reference | the reference | `--kernel-repo <repo> --reference ref.py -n <name> -s spec.yaml` |
| A host project that measures | the host command's `CORRECTNESS` and `VERDICT` lines | `--external-benchmark "<cmd> {trial} {baseline} {variant}"` |

Rules:

1. The oracle is read-only. A session never edits it to make a trial pass.
2. With a reference, the built-in `benchmark` checks the baseline as well as the trial
   against it, every time. When the reference builds the inputs, the session must show the
   baseline passes before it creates a trial; with a baseline oracle, that the baseline
   builds, runs and repeats deterministically.
3. A host result with no correctness verdict is never a pass, and `DONE` must be the last
   line the host command prints (`src/x_forge/external.py` has the contract).
4. `--no-correctness` switches checking off for the dspy engine only. A workspace always
   checks.

A baseline oracle proves "the same as before", not "correct": a bug the kernel already has
passes every check. If the op matters, write a reference and pass it with `--reference`.

## A kernel in another repository

`--kernel-repo PATH` optimizes a kernel that lives in a git checkout, with any workspace
engine. The checkout is read-only.

1. The `kernel-locator` agent explores the repository and writes
   `experiments/kernel_profile.md`: the commit, the file and line of every region, the
   build target and flags, the repository's test and benchmark.
2. Without `-i`, the session writes the baseline as a self-contained copy of the
   repository's kernel, every kernel the op launches in launch order. With an `-i` in the
   target DSL, that file is the baseline and must be a copy of the repository's kernel,
   since port-back diffs baseline against winner.
3. Without a reference, the spec decides the inputs. A spec without `inputs:` makes the
   baseline build them the way the repository's test or call site does, citing file and
   line, and the session first checks that the copy builds, runs and repeats
   deterministically. A spec with `inputs:` uses random tensors, and for a standard op the
   locator writes `<name>_pytorch.py` from the kernel's source.
4. Trials run; `trial finalize` writes `output/<name>_optimized<ext>`.
5. The `port-back` agent turns the winner into a patch (below).

`--target library` optimizes how the repository calls a library (a GEMM, a convolution)
instead of a kernel: the baseline reproduces the call through the library's API, a trial
changes only how the call is made, and the patch goes to the call site, never the library.

`--integration-repo PATH` (repeatable) names repositories the kernel is wired into; a
winner may then change the op's interface and its call sites there.

## Port-back output

The port-back agent clones each repository privately (`x-forge-skill upstream clone`),
commits the change there, writes `output/PR.md`, and runs `x-forge-skill upstream patch`,
which writes:

- `output/upstream.patch` (and `output/upstream-<name>.patch` for each further clone)
  with a `.mbox` of the commits beside each;
- `output/PORT.txt`: the kind of port, base commit and touched files per repository, the
  best trial, and what was verified;
- the measured numbers, appended to `output/PR.md`.

`--kind upstream` keeps the op's schema, signature and call sites. `--kind serving-only`
is for a winner that needs a dispatch by shape or a changed call site; it wires the winner
into the stack and is not for upstream. Touched Python files are compiled; other files are
reported unbuilt.

With `--stack-python`, the agent also builds the port beside that interpreter's stack (in a
new venv under `stack/`, the stack itself unchanged), runs the repository's tests for the op
unpatched and patched, runs the model briefly, and records the verdict with
`upstream patch --stack "PASS|FAIL <evidence>"`. `upstream patch` refuses to finish
without a verdict when a stack is configured, and a port is done only on PASS.

## Knowledge base

The YAML knowledge base is loaded from `KNOWLEDGE_DIR` in this order:

```
knowledge_base/
  common/                 every DSL and device
  common/<device>/        every DSL on this device, e.g. common/cpu/
  <dsl>/common/           every device of the DSL
  <dsl>/<device>/         this DSL on this device, e.g. triton/xpu/
    *.yaml                patterns and constraints, each tagged with a stage
    examples/index.yaml   reference kernels and the stages they show
```

The dspy engine reads it when `KNOWLEDGE_BASE_ENABLED` is set, and each stage sees only
its own patterns, constraints and examples. Workspaces get a link to it: `claude` and
`codex` are told to read it before choosing a trial, and `dspy-agent` has the files of its
DSL and device inlined into its instructions and names the entry behind each trial in its
strategy.

`common/kernel_methodology.yaml` is the workflow for any kernel, AI or HPC:

- **Constraints**, which hold at every stage:
  - the declared precision is part of the kernel: no dtype is narrowed;
  - a correctness check must be able to fail: random inputs, tails, both sides of every
    branch, a relative tolerance;
  - a trial computes what the reference computes, for any input. Computing only what the
    checksum reads (an element matrix's sum instead of the matrix), or a path taken because
    of the benchmark generator's values (a coupling factor that is always zero), voids it,
    even behind a runtime check with a fallback;
  - structural changes come before parameter sweeps (thread count, schedule, tile, simdlen,
    prefetch distance): at most two sweeps per kernel, after every structural idea for its
    shape has a measured verdict.
- **Stages**, in order, each measured against an untouched reference: 0 baseline and a
  sensitive check; 1 classify the kernel (compute, memory, latency or cache bound) from
  measured bytes and FLOPs against the calibration's `triad_gbs` / `bandwidth_gbs` and
  matmul peaks; 2 data layout for the vector lanes and no serialization; 3 a cheaper
  algorithm; 4 instructions. Stage 4 is a trial for every kernel, memory-bound ones too:
  the hot body in the host's widest SIMD intrinsics next to the compiler-vectorized one
  (FMA, registers instead of L1 buffers, in-register transposes, masked branch skipping,
  streaming stores with cache blocking).
- **Done** only when every stage has a measured verdict or a reason it does not apply
  (`per_kernel_completion_checklist`), sizes measured on both sides of the LLC, and any
  rate above peak explained by a reformulation and confirmed by counters.

Beside it, `common/` holds the data layout that makes lanes contiguous on a CPU's SIMD
units and coalesced on a GPU's sub-groups (`data_layout_simd.yaml`) and HPC kernel classes
(`hpc_kernel_classes.yaml`: stencils, SpMV, particles, reductions, solver updates, FFTs);
`common/cpu/simd_isa.yaml` the ISA-specific part for AVX2, AVX-512, NEON and SVE, with the
preferred compilers (icx, then clang, then GCC); `cpp/cpu/hpc_loop_kernel_recipes.yaml`
the methodology applied to HPC loop kernels, one code skeleton per kernel shape. For AI
operators on a CPU, `common/cpu/ai_operators.yaml` holds the layouts, BRGEMM decomposition and
fusion (FC/MLP, convolution, RNN, attention, normalizations, embeddings, low-bit rooflines),
`cpp/cpu/ai_microkernels.yaml` the micro-kernels (register tiles, VNNI, AMX, vector
transcendentals, low-bit weight decoding), `cpp/cpu/prefill_gemm_sfc.yaml` prefill-sized GEMMs
(the space-filling-curve schedule, K splitting, NUMA placement, AMX details) and
`cpp/cpu/llm_inference_recipes.yaml` the LLM
engine recipes (kernels by token count, MoE, exact speculative decoding, tensor parallelism).

The file format is in [DSL.md](DSL.md#step-7-knowledge-base).

## Troubleshooting

| Symptom | Cause |
|---|---|
| `Model.__init__() missing required positional argument` | The spec has no `inits`, or an `inits` value names no dim of the variant |
| `spec dim X is not a parameter of the reference's get_inputs/get_init_inputs` | The variant's dims and the reference's functions disagree |
| `VERDICT: NO_BENCHMARK_CONFIGURED` | `benchmark` was run with neither a host command nor `--builtin-benchmark` |
| `VERDICT: BAD_CONFIGURATION` | `BENCHMARK_MIN_EFFECT` is not a finite number above 0 |
| `VERDICT: BASELINE_NOT_CAPTURED_KERNEL` | The baseline is not the kernel the model ran (see the benchmark gate) |
| `'claude' CLI not found in PATH; auto-launch requested` | The agent CLI is not installed; the workspace was only generated |
| `session completed but recorded no correct trial at or above baseline` | No trial was correct and at least as fast as the baseline; the session log says why |
| Connection errors or retries (dspy) | The prompt may be too large: run fewer `--stages`, or use a model with a larger context |
