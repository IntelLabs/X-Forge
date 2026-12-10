# The native framework

A model's own inference engine, written for it: a C++ core, C++ kernels on the host, SYCL
kernels on an Intel GPU, behind one small kernel interface. It is a framework like any other
to X-Forge's run. The capture agent finds no engine for the model and reports it unsupported;
the patch agent writes the engine in its own repository (`contract.md`); `patch check` gates
its tokens; the run then captures it, names its ops, puts it against the roofline, and
optimizes its kernels in that repository like any other kernel repository.

The goal is the roofline of the whole model. The run prints it (`Model roofline: ...` in the
run's output and in `results/SUMMARY.md`): the time every step would take at the device's
measured bandwidth and peak, against the time the model took (on a host, its wall time with
the timeline off, so what runs between steps counts). A framework that dispatches each small
op on its own pays a fixed cost per op that no kernel change removes; an engine written for one
model pays it once per step instead. So on the host the engine is one parallel region per
decode step from the start: every thread of a team runs the whole forward, a barrier ends
each op, and a kernel is a function each of those threads calls for its share of the op
(`contract.md`, "Structure"; `decode_single_region`). It is the engine's structure, kept by
every later change to a kernel, not a pattern to adopt once the profile asks for it.

- `framework.yaml` -- facts the run's code reads: no upstream to clone, and the quantized gate.
- `contract.md` -- what the tools and the run expect of an engine. Not negotiable.
- `runtime/` -- runtime C to start from: safetensors index (`xf_st.c`), weight binding with
  bf16 / raw-byte storage (`xf_bind.c`), dump and profile hooks (`xf_hooks.c`), the host team
  (`xf_team.h`, `xf_team.c`: one region per forward, the barrier between ops, sub-teams, how
  a thread waits; it builds as C or C++ and binds no thread), a command line (`xf_run.c`),
  and the shared header (`xf.h`). Bring it into the C++ core and adapt it to `contract.md`;
  apart from the team it predates the kernel interface and the timeline.
- `patterns.yaml` -- what earlier engines established: a rule, the pattern, how to check it.
  Add to it what this engine establishes, in its form, with no measured numbers, model names
  or device names.
- `examples/` -- code to read, adapt and test again; signatures are the examples', not a
  contract. `gemm_sfc_schedule.c`: a linear layer's schedule and layouts (weights repacked
  once at load, activations packed once per call into a reused buffer, output tiles along a
  space-filling curve in rounds over K, each accumulated in place by the same thread), with a
  plain-C inner kernel where the engine's own goes and a self-test. `attention_decode_avx512f.c`: full-team decode attention with a
  vector exp2 and split-K partials. `team_decode_step.c`: the structure every host engine
  has -- a forward as one region on the team, kernels as the functions its threads call, the
  end of a step with and without hooks, a sub-team step -- with a self-test. The two older
  examples predate the team and open a region of their own; in an engine they are called
  from the team instead. The body of the region is the thread's share: its thread index and
  count come from the team (`xf_team_tid`, `xf_team_nth`), an `omp for schedule(static)`
  becomes the thread's range (`xf_team_share`), and an implicit barrier between two phases
  becomes `xf_team_barrier`. What the example sets up before its region -- one buffer of
  partials from the caller's scratch, counters zeroed -- cannot be done by every thread:
  the buffer comes from the core's arena, sized once, and whoever consumes a counter resets
  it. The rest of the
  engine's structure comes from the patterns: fused projections and epilogues
  (`virtual_concat_projections`, `gemm_epilogue_activation`, `normalize_while_packing`),
  weights in the kernel's layout (`repack_weights_once_at_load`) and one activation arena
  (`activation_arena_reuse`); the AMX setup is in `cpp/cpu`
  (`matrix_extensions_through_a_library_or_intrinsics`).

The same rules with their code, sources and measured references: `cpp/cpu/ai_microkernels.yaml`
(register tiles, BRGEMM, VNNI, AMX tile kernels, vector exp/tanh, and the in-register decoding
of int2, ternary, MXFP4 and codebook formats), `cpp/cpu/llm_inference_recipes.yaml` (kernels by
token count, MoE spans, split-K decode attention, exact speculative decoding, tensor
parallelism with one-sided sequence-tagged gathers), `cpp/cpu/prefill_gemm_sfc.yaml` (prefill
GEMMs: the SFC schedule's K split, kbf/K_layers choice, SNC placement, C groups, AMX details)
and `common/cpu/ai_operators.yaml`
(layouts, BRGEMM decomposition and fusion of AI operators).

Implementations of low-bit formats worth reading before writing one: llama.cpp's CPU kernels
(`ggml/src/ggml-cpu/`: the quants and the x86 paths), its SYCL backend (`ggml/src/ggml-sycl/`)
and the format definitions in `ggml/src/ggml-quants.c`.
