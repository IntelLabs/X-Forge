/* The team: the threads a host forward runs on, and the barrier between its steps.

   A forward is one parallel region. Every thread of the team runs the same function from its
   first step to its last; a step is a kernel call made by every thread, each doing its share
   of the op, then a barrier. Nothing forks or joins between two steps.

       static void decode(void *p)                    // run by every thread
       {
           model *m = p;
           xf_cpu_embed(&m->ctx, ...);      step_end(m, ...);
           for (each layer) {
               xf_cpu_linear(&m->ctx, ...); step_end(m, ...);
               ...
           }
       }
       xf_team_run(m->ctx.team, decode, m);           // the whole forward

   The end of a step is a barrier. With a hook on (xf.h), one thread then reports the step
   while the others wait at a second barrier, so the step's output is whole and still when it
   is read; with none on, a step pays the one barrier:

       xf_team_barrier(t);
       if (hooks) {
           if (xf_team_tid() == 0) xf_hook_step(hooks, ...);
           xf_team_barrier(t);
       }

   A kernel is a function every thread of the team calls. It takes its share from
   xf_team_tid() / xf_team_nth() (xf_team_share), writes only what is its own, and returns
   without a barrier: the core separates steps. It never opens a parallel region. A kernel
   with phases of its own (pack, then multiply) separates them with xf_team_barrier. Called
   from outside a region -- a kernel check, a test -- the same symbol runs itself on the team
   (XF_TEAM_ENTRY in C++; in C, xf_team_inside() and xf_team_run) and returns once the op is
   complete.

   The team never binds a thread or sets a policy: it runs where the job's launcher placed the
   process and its OpenMP runtime, which also decides what the threads do between two regions. */
#pragma once
#include <stdint.h>

typedef struct xf_team xf_team;
typedef void (*xf_team_fn)(void *arg);

/* nthreads <= 0: the OpenMP default. The team and its barriers are sized from the count
   resolved here; xf_team_size returns it, and per-thread state is sized from that. */
xf_team *xf_team_new(int nthreads);
void xf_team_resize(xf_team *t, int nthreads);   /* outside a region */
void xf_team_free(xf_team *t);
int xf_team_size(const xf_team *t);

/* One parallel region: every thread of the team calls fn(arg); returns when all have. */
void xf_team_run(xf_team *t, xf_team_fn fn, void *arg);

/* Inside a region: this thread's index and the number of threads it shares the op with.
   Outside one: 0 and 1. */
int xf_team_inside(void);
int xf_team_tid(void);
int xf_team_nth(void);

/* [lo, hi) of n items for part i of parts (parts > 0, n * parts within int64), and this
   thread's share of n. */
static inline void xf_split(int64_t n, int64_t parts, int64_t i, int64_t *lo, int64_t *hi)
{
    *lo = n * i / parts;
    *hi = n * (i + 1) / parts;
}
static inline void xf_team_share(int64_t n, int64_t *lo, int64_t *hi)
{
    xf_split(n, xf_team_nth(), xf_team_tid(), lo, hi);
}

/* Every thread calls it; all return once the last has arrived. Waiting threads spin. */
void xf_team_barrier(xf_team *t);

/* A sub-team: an op too small for the whole team is done by some of its threads. The team is
   cut into `groups` runs of consecutive threads and the first members / groups of each run
   take the op (groups = 1: the team's first `members`). Every thread calls enter: it returns
   1 to a member, whose xf_team_tid / xf_team_nth are the sub-team's until it leaves and whose
   xf_team_barrier waits for the sub-team only; 0 to the others, which go on to the next
   barrier of the whole team. A sub-team no smaller than the team is the team.

       if (xf_team_sub_enter(t, members, groups)) {
           xf_cpu_small_op(ctx, ...);
           xf_team_barrier(t);          // the members only, between two ops of theirs
           xf_cpu_next_small_op(ctx, ...);
           xf_team_sub_leave(t);
       }
       xf_team_barrier(t);              // everyone: the end of the step */
int xf_team_sub_enter(xf_team *t, int members, int groups);
void xf_team_sub_leave(xf_team *t);

/* How a thread waits at a barrier, set outside a region. XF_WAIT_PAUSE, the default: PAUSE
   between two looks, on every CPU, and a waiter sees the barrier open at once. XF_WAIT_TPAUSE:
   a timed pause in the light idle state (WAITPKG) where the CPU has it, PAUSE where it does
   not. Only its deadline ends a timed pause, not the barrier opening, so every waiter of every
   barrier starts its next step up to one pause late; a waiting core draws less meanwhile,
   which is worth that only where the package's power limit sets the working cores' clock and
   threads wait for long (sub-teams, uneven steps). Turn it on for a region and measure the
   time per token, with a core per thread. Either way a thread that has waited longer than
   such a team's step takes also yields its time slice at every look: with fewer cores than
   threads (a test, a shared machine) a barrier then costs a yield, not a time slice. */
enum { XF_WAIT_PAUSE = 0, XF_WAIT_TPAUSE = 1 };
void xf_team_wait(xf_team *t, int policy);
int xf_team_wait_policy(const xf_team *t);   /* the policy in effect */

#ifdef __cplusplus
/* f() on every thread of the team. */
template <class F> static inline void xf_team_each(xf_team *t, const F &f)
{
    xf_team_run(t, [](void *p) { (*static_cast<const F *>(p))(); }, const_cast<F *>(&f));
}
/* First statement of a kernel: outside a region, run the call on the team and return.
       void xf_cpu_op(const xf_ctx *c, ...) { XF_TEAM_ENTRY(c->team, xf_cpu_op(c, ...)); ... } */
#define XF_TEAM_ENTRY(team, call)                          \
    do {                                                   \
        if (!xf_team_inside()) {                           \
            xf_team_each((team), [&] { call; });           \
            return;                                        \
        }                                                  \
    } while (0)
#endif
