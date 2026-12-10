"""The native framework's starter runtime: it builds, and the team runs a forward as one region."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

NATIVE = Path(__file__).resolve().parents[1] / "knowledge_base" / "frameworks" / "native"
RUNTIME, EXAMPLE = NATIVE / "runtime", NATIVE / "examples" / "team_decode_step.c"

# What the C++ build of the team needs from the rest of the runtime, which is C.
STUBS = """
#include "xf.h"
#include <cstdio>
#include <cstdlib>
void xf_fatal(const char *fmt, ...) { std::fputs(fmt, stderr); std::exit(2); }
xf_hooks *xf_hooks_from_env(void) { return nullptr; }
void xf_hooks_close(xf_hooks *) {}
void xf_hook_begin(xf_hooks *, int64_t, int64_t) {}
void xf_hook_step(xf_hooks *, const char *, int64_t, const char *, const char *, const char *,
                  const float *, int64_t, int64_t) {}
void xf_hook_end(xf_hooks *) {}
"""


def _env(**extra):
    # The CPUs this process may run on, where the platform says; else the machine's.
    allowed = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    threads = min(4, allowed or 1)
    return {**os.environ, "OMP_NUM_THREADS": str(threads), **extra}


def _cc(name, tmp_path):
    """The compiler, or a skip where it or its OpenMP is missing."""
    found = shutil.which(name)
    if found is None:
        pytest.skip(f"no {name} here")
    probe = tmp_path / ("probe.cpp" if name.endswith("++") else "probe.c")
    probe.write_text("#include <omp.h>\nint main(void) { return omp_get_max_threads() < 1; }\n")
    built = subprocess.run([found, "-fopenmp", str(probe), "-o", str(tmp_path / "probe")],
                           capture_output=True)  # fmt: skip
    if built.returncode:
        pytest.skip(f"{name} here has no OpenMP")
    return found


def test_the_runtime_builds_as_c(tmp_path):
    cc = _cc("gcc", tmp_path)
    for src in sorted(RUNTIME.glob("*.c")):
        subprocess.run([cc, "-std=gnu11", "-fopenmp", "-Wall", "-Werror", "-fsyntax-only",
                        f"-I{RUNTIME}", str(src)], check=True)  # fmt: skip


def test_a_forward_runs_as_one_region_and_reports_its_steps_in_order(tmp_path):
    """Every thread runs the forward; with hooks on, one of them reports between two barriers."""
    cc = _cc("gcc", tmp_path)
    exe = tmp_path / "team"
    sources = [EXAMPLE, *(RUNTIME / f"{n}.c" for n in ("xf_team", "xf_hooks", "xf_bind", "xf_st"))]
    subprocess.run([cc, "-O2", "-fopenmp", "-DXF_TEAM_SELFTEST", f"-I{RUNTIME}", *map(str, sources),
                    "-lm", "-o", str(exe)], check=True)  # fmt: skip
    quiet = subprocess.run([str(exe)], env=_env(), capture_output=True, text=True, timeout=300)
    assert quiet.returncode == 0 and quiet.stdout.strip() == "OK", quiet.stdout + quiet.stderr

    dump, prof = tmp_path / "dump", tmp_path / "profile.jsonl"
    hooked = subprocess.run([str(exe)], env=_env(XF_DUMP=str(dump), XF_PROFILE=str(prof)),
                            capture_output=True, text=True, timeout=300)  # fmt: skip
    assert hooked.returncode == 0 and hooked.stdout.strip() == "OK", hooked.stdout + hooked.stderr
    steps = [json.loads(line) for line in (dump / "index.jsonl").read_text().splitlines()]
    assert [(s["layer"], s["step"]) for s in steps] == [
        (layer, step) for layer in range(3) for step in ("proj", "mix", "residual")
    ]
    assert all((dump / s["file"]).stat().st_size == 4 * s["numel"] for s in steps)
    rows = [json.loads(line) for line in prof.read_text().splitlines()]
    assert {r["step"] for r in rows} == {"layer.proj", "layer.mix", "layer.residual"}
    assert len({r["calls"] for r in rows}) == 1  # every step reported once per layer and forward


def test_the_team_builds_and_runs_as_cpp(tmp_path):
    cxx = _cc("g++", tmp_path)
    stubs, exe = tmp_path / "stubs.cpp", tmp_path / "team"
    stubs.write_text(STUBS)
    subprocess.run([cxx, "-std=c++17", "-O2", "-fopenmp", "-Wall", "-Werror", "-DXF_TEAM_SELFTEST",
                    f"-I{RUNTIME}", "-x", "c++", str(EXAMPLE), str(RUNTIME / "xf_team.c"),
                    str(stubs), "-o", str(exe)], check=True)  # fmt: skip
    got = subprocess.run([str(exe)], env=_env(), capture_output=True, text=True, timeout=300)
    assert got.returncode == 0 and got.stdout.strip() == "OK", got.stdout + got.stderr


SUB_TEAMS = r"""
#include "xf_team.h"
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
void xf_fatal(const char *fmt, ...) { va_list a; va_start(a, fmt); vfprintf(stderr, fmt, a); exit(2); }
static xf_team *team;
static int got[3];
static void count(void *arg)
{
    const int (*ask)[2] = (const int (*)[2])arg;
    for (int i = 0; i < 3; i++) {
        if (xf_team_sub_enter(team, ask[i][0], ask[i][1])) {
            __atomic_fetch_add(&got[i], 1, __ATOMIC_RELAXED);
            xf_team_sub_leave(team);
        }
        xf_team_barrier(team);
    }
}
int main(void)
{
    const int ask[3][2] = {{5, 2}, {9, 3}, {4, 2}};   /* members, groups */
    team = xf_team_new(5);
    if ((uintptr_t)team % 64) { puts("misaligned team"); return 1; }
    xf_team_run(team, count, (void *)ask);
    printf("%d %d %d\n", got[0], got[1], got[2]);
    xf_team_free(team);
    return 0;
}
"""


def test_a_sub_team_no_smaller_than_the_team_is_the_team(tmp_path):
    """Asking for every thread keeps every thread, whatever the groups; a smaller ask is cut."""
    cc = _cc("gcc", tmp_path)
    src, exe = tmp_path / "sub.c", tmp_path / "sub"
    src.write_text(SUB_TEAMS)
    subprocess.run([cc, "-std=gnu11", "-O2", "-fopenmp", "-Wall", "-Werror", f"-I{RUNTIME}",
                    str(src), str(RUNTIME / "xf_team.c"), "-o", str(exe)], check=True)  # fmt: skip
    got = subprocess.run([str(exe)], env=_env(OMP_NUM_THREADS="5", OMP_DYNAMIC="false"),
                         capture_output=True, text=True, timeout=300)  # fmt: skip
    assert got.returncode == 0, got.stdout + got.stderr
    assert got.stdout.split() == ["5", "5", "4"]


def test_no_host_kernel_of_the_contract_opens_a_region_of_its_own():
    """The contract, the framework's facts, the example and the team's header agree on it."""
    contract = " ".join((NATIVE / "contract.md").read_text().split())
    assert yaml.safe_load((NATIVE / "framework.yaml").read_text())["host_team"] is True
    assert "one parallel region over the whole forward" in contract
    assert "It contains no `#pragma omp parallel`" in contract
    assert "omp parallel" not in EXAMPLE.read_text()
    assert "omp parallel" not in (RUNTIME / "xf_team.h").read_text()
