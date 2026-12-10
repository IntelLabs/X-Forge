/* The team (xf_team.h): one parallel region per forward, a spin barrier between its steps,
   sub-teams, and what a thread does while it waits. Plain C that also builds as C++. */
#include "xf_team.h"
#include "xf.h"
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#include <immintrin.h>
#include <x86intrin.h>
#define XF_X86 1
#endif

/* Threads arrive in groups of XF_GS consecutive ids, each group counting on a cache line of
   its own; a group's last arrival counts on the top line, and the last of those releases
   everyone by advancing the epoch. An arrival then contends with its group, not the team. */
#define XF_GS 16
#define XF_LINE 64   /* bytes of a cache line */
/* Unsigned: the epoch counts every barrier of the process's life and may wrap. */
typedef struct { unsigned v; } __attribute__((aligned(XF_LINE))) xf_line;
typedef char xf_line_is_one_line[sizeof(xf_line) == XF_LINE ? 1 : -1];
typedef struct { xf_line top, epoch, *grp; } xf_barrier;

struct xf_team {
    int nth, tpause;
    xf_barrier bar, sub;
};

static __thread int tls_inside, tls_tid, tls_nth = 1;
static __thread int tls_sub, tls_team_tid, tls_team_nth;

/* A wait longer than a step of a team with a core per thread takes: from then on the waiter
   also yields its time slice at every look, so a team with fewer cores than threads advances
   at the cost of a yield, not of a time slice, per barrier. The two limits are about the same
   wait in time: a timed pause lasts many PAUSEs. */
#define XF_SPINS_BEFORE_YIELD (1 << 10)
#define XF_TPAUSE_TICKS 2000   /* time stamp counter ticks of one timed pause */
#define XF_TPAUSES_BEFORE_YIELD (1 << 5)

#ifdef XF_X86
static int has_waitpkg(void)
{
    unsigned a, b, c, d;
    /* CPUID leaf 7, subleaf 0: ECX bit 5 is WAITPKG */
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((c >> 5) & 1);
}
__attribute__((target("waitpkg"))) static void tpause_once(void)
{
    _tpause(1, __rdtsc() + XF_TPAUSE_TICKS);   /* control bit 0 set: the lighter state */
}
#endif

static inline void wait_once(int tpause, int spins)
{
    /* then wait as before the yield: a long timed wait stays in the light state */
    if (spins >= (tpause ? XF_TPAUSES_BEFORE_YIELD : XF_SPINS_BEFORE_YIELD)) sched_yield();
#ifdef XF_X86
    if (tpause) tpause_once();
    else _mm_pause();
#else
    (void)tpause;
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
#endif
}

static void barrier_init(xf_barrier *b, int nth)
{
    size_t ng = (size_t)(nth + XF_GS - 1) / XF_GS;
    b->top.v = b->epoch.v = 0;
    b->grp = (xf_line *)aligned_alloc(XF_LINE, ng * sizeof(xf_line));   /* a multiple of it */
    if (!b->grp) xf_fatal("out of memory (barrier of %d threads)", nth);
    for (size_t g = 0; g < ng; g++) b->grp[g].v = 0;
}

static void barrier_wait(xf_barrier *b, int tid, int nth, int tpause)
{
    if (nth <= 1) return;
    const int g = tid / XF_GS;
    const unsigned ng = (unsigned)(nth + XF_GS - 1) / XF_GS;
    const unsigned gsize = (unsigned)(nth - g * XF_GS < XF_GS ? nth - g * XF_GS : XF_GS);
    /* Every thread of this barrier reads the same epoch: it advances only once all have
       arrived. Whoever completes a counter resets it; nobody counts on it again before the
       epoch's store, which publishes the resets with it. */
    const unsigned e = __atomic_load_n(&b->epoch.v, __ATOMIC_ACQUIRE);
    if (__atomic_fetch_add(&b->grp[g].v, 1, __ATOMIC_ACQ_REL) == gsize - 1) {
        __atomic_store_n(&b->grp[g].v, 0, __ATOMIC_RELAXED);
        if (__atomic_fetch_add(&b->top.v, 1, __ATOMIC_ACQ_REL) == ng - 1) {
            __atomic_store_n(&b->top.v, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&b->epoch.v, e + 1, __ATOMIC_RELEASE);
            return;
        }
    }
    for (int spins = 0; __atomic_load_n(&b->epoch.v, __ATOMIC_ACQUIRE) == e; spins++)
        wait_once(tpause, spins);
}

static int resolve(int nthreads)
{
    if (nthreads > 0) return nthreads;
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

xf_team *xf_team_new(int nthreads)
{
    /* its barrier lines are cache-line aligned, so the team is too; a struct's size is a
       multiple of its alignment, as aligned_alloc needs */
    xf_team *t = (xf_team *)aligned_alloc(XF_LINE, sizeof *t);
    if (!t) xf_fatal("out of memory (team)");
    memset(t, 0, sizeof *t);
    t->nth = resolve(nthreads);
    barrier_init(&t->bar, t->nth);
    barrier_init(&t->sub, t->nth);
    return t;
}

void xf_team_resize(xf_team *t, int nthreads)
{
    if (tls_inside) xf_fatal("xf_team_resize inside a region");
    free(t->bar.grp);
    free(t->sub.grp);
    t->nth = resolve(nthreads);
    barrier_init(&t->bar, t->nth);
    barrier_init(&t->sub, t->nth);
}

void xf_team_free(xf_team *t)
{
    if (!t) return;
    free(t->bar.grp);
    free(t->sub.grp);
    free(t);
}

int xf_team_size(const xf_team *t) { return t->nth; }

static void member(xf_team_fn fn, void *arg, int tid, int nth)
{
    tls_tid = tid, tls_nth = nth, tls_sub = 0, tls_inside = 1;
    fn(arg);
    tls_tid = 0, tls_nth = 1, tls_sub = 0, tls_inside = 0;
}

void xf_team_run(xf_team *t, xf_team_fn fn, void *arg)
{
    if (tls_inside) xf_fatal("xf_team_run inside a region");
#ifdef _OPENMP
    #pragma omp parallel num_threads(t->nth)
    member(fn, arg, omp_get_thread_num(), omp_get_num_threads());   /* the runtime may give fewer */
#else
    (void)t;
    member(fn, arg, 0, 1);
#endif
}

int xf_team_inside(void) { return tls_inside; }
int xf_team_tid(void) { return tls_tid; }
int xf_team_nth(void) { return tls_nth; }

void xf_team_barrier(xf_team *t)
{
    barrier_wait(tls_sub ? &t->sub : &t->bar, tls_tid, tls_nth, t->tpause);
}

int xf_team_sub_enter(xf_team *t, int members, int groups)
{
    (void)t;
    if (tls_sub) xf_fatal("xf_team_sub_enter inside a sub-team");
    int nth = tls_nth, tid = tls_tid;
    if (members >= nth) return 1;                 /* the team itself */
    if (members < 1) members = 1;
    if (groups < 1) groups = 1;
    if (groups > members) groups = members;
    if (groups > nth) groups = nth;
    int per = members / groups;
    if (per > nth / groups) per = nth / groups;   /* no more than the smallest run holds */
    if (per * groups >= nth) return 1;            /* every thread a member: the team */
    int g = (int)((int64_t)tid * groups / nth);
    while ((int64_t)nth * (g + 1) / groups <= tid) g++;
    while ((int64_t)nth * g / groups > tid) g--;
    int off = tid - (int)((int64_t)nth * g / groups);
    if (off >= per) return 0;
    tls_team_tid = tid, tls_team_nth = nth;
    tls_tid = g * per + off, tls_nth = per * groups, tls_sub = 1;
    return 1;
}

void xf_team_sub_leave(xf_team *t)
{
    (void)t;
    if (!tls_sub) return;
    tls_tid = tls_team_tid, tls_nth = tls_team_nth, tls_sub = 0;
}

void xf_team_wait(xf_team *t, int policy)
{
    if (tls_inside) xf_fatal("xf_team_wait inside a region");
#ifdef XF_X86
    t->tpause = policy == XF_WAIT_TPAUSE && has_waitpkg();
#else
    (void)policy;
    t->tpause = 0;
#endif
}

int xf_team_wait_policy(const xf_team *t) { return t->tpause ? XF_WAIT_TPAUSE : XF_WAIT_PAUSE; }
