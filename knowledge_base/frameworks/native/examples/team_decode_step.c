/* Example: a host forward as one parallel region (runtime/xf_team.h). Every thread of the
 * team runs the forward from its first step to its last; a step is a kernel call made by
 * every thread, each doing its share, then a barrier. Kernels open no region of their own.
 * Verified by its own self-test against the same steps run serially:
 *     cc -O2 -fopenmp -DXF_TEAM_SELFTEST -I../runtime team_decode_step.c ../runtime/xf_team.c \
 *        ../runtime/xf_hooks.c ../runtime/xf_bind.c ../runtime/xf_st.c -lm -o t && ./t
 * (with XF_DUMP or XF_PROFILE set it reports every step from one thread, between two barriers).
 *
 *  - A kernel has two parts: the thread's share (linear_share), and the exported symbol,
 *    which calls the share when a team is running and otherwise runs it on the team itself,
 *    so a kernel check or a test can call the symbol on its own. C++ writes the second part
 *    as XF_TEAM_ENTRY.
 *  - The core ends every step (step_end): one barrier, and with a hook on, the report from
 *    thread 0 and a second barrier that keeps the output still while it is read.
 *  - A step too small for the whole team runs on a sub-team; the others wait at the step's
 *    barrier. The sub-team's own barrier separates two ops it does in a row. */
#include "xf.h"
#include "xf_team.h"

/* ---- kernels: this thread's share of the op, no barrier, no region ---- */

/* y[N] = w[N][K] . x[K], rows split across the team */
typedef struct { const float *x, *w; float *y; int64_t N, K; } linear_args;
static void linear_share(void *p)
{
    const linear_args *a = (const linear_args *)p;
    int64_t lo, hi;
    xf_team_share(a->N, &lo, &hi);
    for (int64_t n = lo; n < hi; n++) {
        double acc = 0;
        for (int64_t k = 0; k < a->K; k++) acc += (double)a->w[n * a->K + k] * a->x[k];
        a->y[n] = (float)acc;
    }
}
__attribute__((noinline)) void xf_cpu_linear(const xf_ctx *c, const float *x, const float *w,
                                             float *y, int64_t N, int64_t K)
{
    linear_args a = {x, w, y, N, K};
    if (xf_team_inside()) linear_share(&a);
    else xf_team_run(c->team, linear_share, &a);
}

/* h[N] += x[N] */
typedef struct { const float *x; float *h; int64_t N; } add_args;
static void add_share(void *p)
{
    const add_args *a = (const add_args *)p;
    int64_t lo, hi;
    xf_team_share(a->N, &lo, &hi);
    for (int64_t n = lo; n < hi; n++) a->h[n] += a->x[n];
}
__attribute__((noinline)) void xf_cpu_add(const xf_ctx *c, const float *x, float *h, int64_t N)
{
    add_args a = {x, h, N};
    if (xf_team_inside()) add_share(&a);
    else xf_team_run(c->team, add_share, &a);
}

/* ---- the core ---- */

typedef struct {
    xf_ctx ctx;
    int64_t L, D;
    int small;         /* the threads a small step is worth */
    const float *w;    /* [L][D][D] */
    float *h, *o;      /* the residual stream and a step's output, [D] */
} model;

static void step_end(const model *m, int64_t layer, const char *step, const char *op,
                     const float *y, int64_t numel)
{
    xf_team *t = m->ctx.team;
    xf_team_barrier(t);
    if (!m->ctx.hooks) return;
    if (xf_team_tid() == 0) xf_hook_step(m->ctx.hooks, "layer", layer, step, op, "", y, numel, 1);
    xf_team_barrier(t);
}

static void decode(void *p)   /* run by every thread of the team */
{
    const model *m = (const model *)p;
    const xf_ctx *c = &m->ctx;
    const int64_t D = m->D;
    for (int64_t l = 0; l < m->L; l++) {
        const float *w = m->w + l * D * D;
        xf_cpu_linear(c, m->h, w, m->o, D, D);
        step_end(m, l, "proj", "linear", m->o, D);
        if (xf_team_sub_enter(c->team, m->small, 1)) {
            xf_cpu_add(c, m->o, m->h, D);
            xf_team_barrier(c->team);   /* the sub-team's: the next op reads all of h */
            xf_cpu_linear(c, m->h, w, m->o, D, D);
            xf_team_sub_leave(c->team);
        }
        step_end(m, l, "mix", "linear", m->o, D);
        xf_cpu_add(c, m->o, m->h, D);
        step_end(m, l, "residual", "add", m->h, D);
    }
}

void forward(model *m)
{
    xf_hook_begin(m->ctx.hooks, 1, 0);
    xf_team_run(m->ctx.team, decode, m);   /* the one region of this forward */
    xf_hook_end(m->ctx.hooks);
}

#ifdef XF_TEAM_SELFTEST
#include <stdio.h>
#include <stdlib.h>

static void matvec(const float *w, const float *x, float *y, int64_t D)
{
    for (int64_t n = 0; n < D; n++) {
        double acc = 0;
        for (int64_t k = 0; k < D; k++) acc += (double)w[n * D + k] * x[k];
        y[n] = (float)acc;
    }
}

int main(void)
{
    enum { L = 3, D = 67 };
    float *w = (float *)malloc(sizeof(float) * L * D * D);
    float h0[D], want_h[D], want_o[D], alone[D], h[D], o[D];
    if (!w) {
        printf("FAIL: out of memory\n");
        return 1;
    }
    unsigned s = 1;
    for (int i = 0; i < L * D * D; i++)
        w[i] = ((s = s * 1664525u + 1013904223u) >> 8) / 16777216.f / D - .5f / D;
    for (int i = 0; i < D; i++) h0[i] = (float)(i % 7) - 3.f;
    memcpy(want_h, h0, sizeof h0);
    for (int l = 0; l < L; l++)
        for (int pass = 0; pass < 2; pass++) {
            matvec(w + l * D * D, want_h, want_o, D);
            for (int n = 0; n < D; n++) want_h[n] += want_o[n];
        }
    matvec(w, h0, alone, D);

    xf_hooks *hooks = xf_hooks_from_env();
    xf_team *team = xf_team_new(0);
    /* the default, the small ones, and one thread more than two of the barrier's groups */
    const int dflt = xf_team_size(team), sizes[] = {dflt, 1, 2, 3, 5, 2 * 16 + 1};
    for (size_t i = 0; i < sizeof sizes / sizeof *sizes; i++)
        for (int policy = XF_WAIT_PAUSE; policy <= XF_WAIT_TPAUSE; policy++)
            for (int small = 1; small <= 4; small += 3) {
                xf_team_resize(team, sizes[i]);
                xf_team_wait(team, policy);
                model m = {{xf_team_size(team), team, 0, hooks}, L, D, small, w, h, o};
                const int reps = sizes[i] > dflt ? 3 : 100;   /* more threads than given: slow */
                for (int r = 0; r < reps; r++) {
                    memcpy(h, h0, sizeof h0);
                    forward(&m);
                    if (memcmp(h, want_h, sizeof h) || memcmp(o, want_o, sizeof o)) {
                        printf("FAIL: %d threads, wait %d, sub-team %d, forward %d\n", sizes[i],
                               policy, small, r);
                        return 1;
                    }
                }
                xf_cpu_linear(&m.ctx, h0, w, o, D, D);   /* outside a region: runs itself */
                if (memcmp(o, alone, sizeof o)) {
                    printf("FAIL: %d threads, the kernel on its own\n", sizes[i]);
                    return 1;
                }
            }
    xf_team_free(team);
    xf_hooks_close(hooks);
    free(w);
    printf("OK\n");
    return 0;
}
#endif
