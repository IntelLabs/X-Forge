/* Example: the schedule and operand layouts of a space-filling-curve GEMM, adapted from
 * github.com/libxsmm/sfc_ca_gemm (Intel, BSD-3-Clause; arXiv 2601.16294) without its LIBXSMM
 * and oneDNN dependencies. Verified by its own self-test against a naive GEMM:
 *     cc -O2 -fopenmp -DXF_SFC_SELFTEST gemm_sfc_schedule.c -o t && ./t
 *
 * y[M][N] = x[M][K] . w[N][K]^T, a linear layer: M tokens, N output features (the source
 * names them the other way round: its A is the weights, its M the output features).
 *  - Weights are repacked once, at load, into the blocked layout the inner kernel reads
 *    (repack_weights_once_at_load): wp[Nb][Kb][bk/V][bn][V], V the dot instruction's pack
 *    factor along K (2 for bf16 pairs, 4 for int8 quads, 1 for fp32).
 *  - Activations are packed once per call, by all threads together, into a buffer the caller
 *    allocated once (amx_pack_once_shared, activation_arena_reuse): xp[Mb][Kb][bm][bk].
 *    Output tiles accumulate in place in y over the rounds (zeroed in the first), as the
 *    source's BRGEMM accumulates into C. Nothing here allocates per call.
 *  - The M x N tile grid is ordered along a generalized Hilbert curve, computed once at load
 *    (space_filling_tile_order), over cells of m_step x n_step tiles visited in row order
 *    inside each cell, as in the source (whose size heuristic often picks 2 x 1). K runs in rounds of kbf blocks; in every round a static
 *    schedule gives each thread the same contiguous run of the curve, so a thread's output
 *    tiles stay in its own cache across rounds and all threads read the same K slice of the
 *    operands, which the shared cache then holds once. The same owner every round is also why
 *    no barrier is needed between rounds.
 *  - Per-thread setup (an AMX tile configuration) goes once per thread per call, before the
 *    rounds, and its release after them -- not per tile or per K step.
 * The inner block kernel is plain C on purpose: an engine puts its AMX or AVX-512 micro-kernel
 * there, reading the same layouts. Left out from the source: K split across groups of
 * threads with a reduction when K dominates (K_layers), each round's blocks stored
 * contiguously ("round-major"), prefetching the next output tile, and its block-size
 * heuristics and performance model; knowledge_base/cpp/cpu/prefill_gemm_sfc.yaml has them. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

/****************************************************************************************
  BSD 2-Clause License

  Copyright (c) 2018, Jakub Červený
  All rights reserved.

  Redistribution and use in source and binary forms, with or without
  modification, are permitted provided that the following conditions are met:

  * Redistributions of source code must retain the above copyright notice, this
    list of conditions and the following disclaimer.

  * Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
****************************************************************************************/

/* The generalized Hilbert functions are from https://github.com/jakubcerveny/gilbert,
 * as sfc_ca_gemm carries them (made static here). */

static int sgn(int x) {
  if (x < 0) { return -1; }
  if (x > 0) { return  1; }
  return 0;
}

static int gilbert_d2xy_r(int dst_idx, int cur_idx, int *xres, int *yres,
                          int ax, int ay, int bx, int by) {
  int nxt_idx;
  int w, h, x, y, dax, day, dbx, dby, di;
  int ax2, ay2, bx2, by2, w2, h2;

  w = abs(ax + ay);
  h = abs(bx + by);
  x = *xres;
  y = *yres;
  dax = sgn(ax);  /* unit major direction */
  day = sgn(ay);
  dbx = sgn(bx);  /* unit orthogonal direction */
  dby = sgn(by);
  di = dst_idx - cur_idx;

  if (h == 1) { *xres = x + dax*di; *yres = y + day*di; return 0; }
  if (w == 1) { *xres = x + dbx*di; *yres = y + dby*di; return 0; }

  ax2 = ax >> 1;  /* floor */
  ay2 = ay >> 1;
  bx2 = bx >> 1;
  by2 = by >> 1;
  w2 = abs(ax2 + ay2);
  h2 = abs(bx2 + by2);

  if ((2*w) > (3*h)) {
    if ((w2 & 1) && (w > 2)) { ax2 += dax; ay2 += day; }  /* prefer even steps */
    /* long case: split in two parts only */
    nxt_idx = cur_idx + abs((ax2 + ay2)*(bx + by));
    if ((cur_idx <= dst_idx) && (dst_idx < nxt_idx)) {
      *xres = x; *yres = y;
      return gilbert_d2xy_r(dst_idx, cur_idx, xres, yres, ax2, ay2, bx, by);
    }
    cur_idx = nxt_idx;
    *xres = x + ax2; *yres = y + ay2;
    return gilbert_d2xy_r(dst_idx, cur_idx, xres, yres, ax-ax2, ay-ay2, bx, by);
  }

  if ((h2 & 1) && (h > 2)) { bx2 += dbx; by2 += dby; }  /* prefer even steps */

  /* standard case: one step up, one long horizontal, one step down */
  nxt_idx = cur_idx + abs((bx2 + by2)*(ax2 + ay2));
  if ((cur_idx <= dst_idx) && (dst_idx < nxt_idx)) {
    *xres = x; *yres = y;
    return gilbert_d2xy_r(dst_idx, cur_idx, xres, yres, bx2, by2, ax2, ay2);
  }
  cur_idx = nxt_idx;

  nxt_idx = cur_idx + abs((ax + ay)*((bx - bx2) + (by - by2)));
  if ((cur_idx <= dst_idx) && (dst_idx < nxt_idx)) {
    *xres = x + bx2; *yres = y + by2;
    return gilbert_d2xy_r(dst_idx, cur_idx, xres, yres, ax, ay, bx-bx2, by-by2);
  }
  cur_idx = nxt_idx;

  *xres = x + (ax - dax) + (bx2 - dbx);
  *yres = y + (ay - day) + (by2 - dby);
  return gilbert_d2xy_r(dst_idx, cur_idx, xres, yres, -bx2, -by2, -(ax-ax2), -(ay-ay2));
}

static int gilbert_d2xy(int *x, int *y, int idx, int w, int h) {
  *x = 0;
  *y = 0;
  if (w >= h) { return gilbert_d2xy_r(idx, 0, x, y, w, 0, 0, h); }
  return gilbert_d2xy_r(idx, 0, x, y, 0, h, w, 0);
}

/* ---- at load ------------------------------------------------------------------------- */

/* The curve over the Mb x Nb tile grid, in cells of m_step x n_step tiles (each dividing its
 * side; 1 and 1 for a curve over single tiles): map[2s], map[2s+1] = tile (im, in) visited
 * s-th. */
int *xf_sfc_map(int Mb, int Nb, int m_step, int n_step) {
  if (Mb % m_step || Nb % n_step) return NULL;
  int *map = (int *)malloc(sizeof(int) * 2 * (size_t)Mb * (size_t)Nb);
  if (!map) return NULL;
  const int Mc = Mb / m_step, Nc = Nb / n_step;
  for (int c = 0; c < Mc * Nc; c++) {
    int mc, nc;
    gilbert_d2xy(&mc, &nc, c, Mc, Nc);
    for (int ms = 0; ms < m_step; ms++)
      for (int ns = 0; ns < n_step; ns++) {
        const int s = (c * m_step + ms) * n_step + ns;
        map[2 * s] = mc * m_step + ms;
        map[2 * s + 1] = nc * n_step + ns;
      }
  }
  return map;
}

/* w[N][K] -> wp[Nb][Kb][bk/V][bn][V], zero-padded to whole blocks; bk is a multiple of V. */
size_t xf_sfc_w_floats(int64_t N, int64_t K, int bn, int bk) {
  return (size_t)((N + bn - 1) / bn) * bn * (size_t)((K + bk - 1) / bk) * bk;
}

void xf_sfc_pack_w(const float *w, float *wp, int64_t N, int64_t K, int bn, int bk, int V) {
  const int64_t Nb = (N + bn - 1) / bn, Kb = (K + bk - 1) / bk;
  #pragma omp parallel for collapse(2) schedule(static)
  for (int64_t in = 0; in < Nb; in++)
    for (int64_t kb = 0; kb < Kb; kb++) {
      float *dst = wp + (in * Kb + kb) * (int64_t)bk * bn;
      for (int t = 0; t < bk; t++)
        for (int j = 0; j < bn; j++) {
          const int64_t n = in * bn + j, k = kb * bk + t;
          dst[((int64_t)(t / V) * bn + j) * V + t % V] = (n < N && k < K) ? w[n * K + k] : 0.f;
        }
    }
}

/* ---- per call ------------------------------------------------------------------------ */

/* Plain-C stand-in for the micro-kernel: c[mv][nv] (row stride ldc) += x block . w block
 * over nk K blocks; the blocks are padded, the output is not. */
static void block_kernel(const float *xb, const float *wb, float *c, int64_t ldc, int mv, int nv,
                         int64_t nk, int bm, int bn, int bk, int V) {
  for (int64_t r = 0; r < nk; r++, xb += (int64_t)bm * bk, wb += (int64_t)bk * bn)
    for (int i = 0; i < mv; i++)
      for (int t = 0; t < bk; t++) {
        const float a = xb[i * bk + t];
        const float *wr = wb + (int64_t)(t / V) * bn * V + t % V;
        for (int j = 0; j < nv; j++) c[i * ldc + j] += a * wr[j * V];
      }
}

/* xp: the caller's buffer of Mb*bm * Kb*bk floats, allocated once and reused across calls. */
void xf_sfc_linear(const float *x, const float *wp, float *y, float *xp, const int *map,
                   int64_t M, int64_t N, int64_t K, int bm, int bn, int bk, int V, int kbf) {
  const int64_t Mb = (M + bm - 1) / bm, Nb = (N + bn - 1) / bn, Kb = (K + bk - 1) / bk;
  #pragma omp parallel
  {
    /* Pack x once, all threads together: xp[Mb][Kb][bm][bk], zero-padded. */
    #pragma omp for collapse(2) schedule(static)
    for (int64_t im = 0; im < Mb; im++)
      for (int64_t kb = 0; kb < Kb; kb++) {
        float *dst = xp + (im * Kb + kb) * (int64_t)bm * bk;
        for (int i = 0; i < bm; i++)
          for (int t = 0; t < bk; t++) {
            const int64_t m = im * bm + i, k = kb * bk + t;
            dst[i * bk + t] = (m < M && k < K) ? x[m * K + k] : 0.f;
          }
      }  /* implicit barrier: every tile below reads the whole packed x */

    /* Once per thread per call: an AMX engine loads its tile configuration here. */
    for (int64_t k0 = 0; k0 < Kb; k0 += kbf) {
      const int64_t nk = Kb - k0 < kbf ? Kb - k0 : kbf;
      #pragma omp for schedule(static) nowait
      for (int64_t s = 0; s < Mb * Nb; s++) {
        const int64_t im = map[2 * s], in = map[2 * s + 1];
        const int mv = M - im * bm < bm ? (int)(M - im * bm) : bm;
        const int nv = N - in * bn < bn ? (int)(N - in * bn) : bn;
        float *c = y + im * bm * N + in * bn;
        if (k0 == 0)  /* the first round starts the tile; later ones add to it */
          for (int i = 0; i < mv; i++) memset(c + i * N, 0, sizeof(float) * (size_t)nv);
        block_kernel(xp + (im * Kb + k0) * (int64_t)bm * bk, wp + (in * Kb + k0) * (int64_t)bk * bn,
                     c, N, mv, nv, nk, bm, bn, bk, V);
      }
    }
    /* ... and releases the tiles here, after its last tile of this call. */
  }
}

#ifdef XF_SFC_SELFTEST
#include <math.h>
#include <stdio.h>

int main(void) {
  const int64_t M = 67, N = 45, K = 70;
  const int bm = 16, bn = 8, bk = 8, kbf = 3;
  const int steps[][2] = {{1, 1}, {1, 2}, {5, 3}};
  int bad = 0;
  float *x = malloc(sizeof(float) * M * K), *w = malloc(sizeof(float) * N * K);
  float *y = malloc(sizeof(float) * M * N);
  srand(1);
  for (int64_t i = 0; i < M * K; i++) x[i] = (float)rand() / RAND_MAX - 0.5f;
  for (int64_t i = 0; i < N * K; i++) w[i] = (float)rand() / RAND_MAX - 0.5f;
  const int Mb = (M + bm - 1) / bm, Nb = (N + bn - 1) / bn, Kb = (K + bk - 1) / bk;
  float *xp = malloc(sizeof(float) * (size_t)Mb * bm * Kb * bk);
  float *wp = malloc(sizeof(float) * xf_sfc_w_floats(N, K, bn, bk));
  for (int st = 0; st < 3; st++) {
    int *map = xf_sfc_map(Mb, Nb, steps[st][0], steps[st][1]);
    int *seen = calloc((size_t)Mb * Nb, sizeof(int));
    for (int s = 0; s < Mb * Nb; s++) seen[map[2 * s] * Nb + map[2 * s + 1]]++;
    for (int s = 0; s < Mb * Nb; s++) bad += seen[s] != 1;  /* every tile exactly once */
    for (int V = 1; V <= 4; V *= 2) {
      xf_sfc_pack_w(w, wp, N, K, bn, bk, V);
      for (int64_t i = 0; i < M * N; i++) y[i] = NAN;  /* the first round must overwrite */
      xf_sfc_linear(x, wp, y, xp, map, M, N, K, bm, bn, bk, V, kbf);
      for (int64_t m = 0; m < M; m++)
        for (int64_t n = 0; n < N; n++) {
          double ref = 0;
          for (int64_t k = 0; k < K; k++) ref += (double)x[m * K + k] * w[n * K + k];
          if (!(fabs(y[m * N + n] - ref) <= 1e-4 * (1 + fabs(ref)))) bad++;
        }
    }
    free(map);
    free(seen);
  }
  printf("%s (%d mismatches)\n", bad ? "FAIL" : "ok", bad);
  return bad != 0;
}
#endif
