// Landscape step for everest_erode.py. clang -O3 -ffast-math -shared -fPIC. Grids are n*n float, row major.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct { float k; int32_t i; } Q;
static inline void push(Q *h, int *m, float k, int32_t i) { int c = (*m)++; while (c) { int p = (c - 1) >> 1; if (h[p].k <= k) break; h[c] = h[p]; c = p; } h[c].k = k; h[c].i = i; }
static inline Q pop(Q *h, int *m) { Q r = h[0], x = h[--(*m)]; int c = 0, n = *m; for (;;) { int d = 2 * c + 1; if (d >= n) break; if (d + 1 < n && h[d + 1].k < h[d].k) d++; if (h[d].k >= x.k) break; h[c] = h[d]; c = d; } h[c] = x; return r; }
static inline uint32_t rnd(uint32_t x) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x * 2654435761u; }

// Priority flood from the border and all fixed cells: order (ascending), receiver, distance code. jit randomises the receiver choice (breaks D8 grid alignment).
// area: in = local source area (cells), out = accumulated drainage area (cells).
void flow(const float *h, const uint8_t *fix, int n, float jit, uint32_t seed, int32_t *ord, int32_t *rcv, uint8_t *diag, float *area) {
  const int N = n * n, D[8] = {-n, 1, n, -1, -n + 1, n + 1, n - 1, -n - 1};
  Q *q = malloc(sizeof(Q) * (size_t)(N + 1)); int m = 0, o = 0;
  uint8_t *st = calloc(N, 1); float *f = malloc(sizeof(float) * N);
  for (int i = 0; i < N; i++) { int x = i % n, y = i / n; if (x == 0 || y == 0 || x == n - 1 || y == n - 1 || fix[i]) { st[i] = 1; f[i] = h[i]; rcv[i] = i; push(q, &m, h[i], i); } }
  while (m) {
    Q c = pop(q, &m); int i = c.i, x = i % n, y = i / n; ord[o++] = i;
    if (x == 0 || y == 0 || x == n - 1 || y == n - 1) { for (int d = 0; d < 8; d++) { int xx = x + (d == 1 || d == 4 || d == 5) - (d == 3 || d == 6 || d == 7), yy = y + (d == 2 || d == 5 || d == 6) - (d == 0 || d == 4 || d == 7); if (xx < 0 || yy < 0 || xx >= n || yy >= n) continue; int j = yy * n + xx; if (!st[j]) { st[j] = 1; f[j] = h[j] > c.k ? h[j] : c.k + 1e-3f; rcv[j] = i; diag[j] = d > 3; push(q, &m, f[j], j); } } continue; }
    for (int d = 0; d < 8; d++) { int j = i + D[d]; if (!st[j]) { st[j] = 1; f[j] = h[j] > c.k ? h[j] : c.k + 1e-3f; rcv[j] = i; diag[j] = d > 3; push(q, &m, f[j], j); } }
  }
  for (int y = 1; y < n - 1; y++) for (int x = 1; x < n - 1; x++) {     // steepest (jittered) descent on the filled surface
    int i = y * n + x; if (fix[i]) continue; float b = 0; uint32_t r = rnd(seed ^ (uint32_t)(i * 7919 + 13));
    for (int d = 0; d < 8; d++) { float s = f[i] - f[i + D[d]]; if (s <= 0) continue; if (d > 3) s *= 0.70710678f; r = rnd(r + d); s *= 1.f + jit * ((r >> 8) * (1.f / 16777216.f) - 0.5f); if (s > b) { b = s; rcv[i] = i + D[d]; diag[i] = d > 3; } }
  }
  for (int k = N - 1; k >= 0; k--) { int i = ord[k]; if (rcv[i] != i) area[rcv[i]] += area[i]; }
  free(q); free(st); free(f);
}

// Implicit stream power (Braun & Willett): dh/dt = -K A^m S. K already contains dt. Cells below their receiver are left alone (or filled by fill*gap).
void incise(float *h, const float *K, const float *area, int n, float dx, float mexp, float fill, const int32_t *ord, const int32_t *rcv, const uint8_t *diag) {
  const int N = n * n;
  for (int k = 0; k < N; k++) { int i = ord[k], r = rcv[i]; if (r == i) continue; float g = h[r] - h[i]; if (g >= 0) { h[i] += fill * g; continue; }
    float f = K[i] * powf(area[i] * dx * dx, mexp) / (dx * (diag[i] ? 1.41421356f : 1.f)); h[i] = (h[i] + f * h[r]) / (1.f + f); }
}

// Slope limit by mass transfer (rock fall building aprons) plus linear creep. Sc = tan(critical slope) per cell, D = creep share per pass.
void creep(float *h, const float *Sc, const float *D, const uint8_t *fix, int n, float dx, float rate, int it) {
  const int N = n * n, O[4] = {1, n, n + 1, n - 1}; const float L[4] = {1, 1, 1.41421356f, 1.41421356f}, w[4] = {1, 1, .5f, .5f};
  float *d = malloc(sizeof(float) * N);
  while (it--) {
    memset(d, 0, sizeof(float) * N);
    for (int y = 0; y < n - 1; y++) for (int x = 1; x < n - 1; x++) { int i = y * n + x;
      for (int k = 0; k < 4; k++) { int j = i + O[k]; float g = h[i] - h[j], a = fabsf(g), s = (g > 0 ? Sc[i] : Sc[j]) * dx * L[k], e = a - s; float t = (D[i] + D[j]) * 0.5f * a + (e > 0 ? rate * e : 0); t *= w[k]; if (g > 0) { d[i] -= t; d[j] += t; } else { d[i] += t; d[j] -= t; } } }
    for (int i = 0; i < N; i++) if (!fix[i]) h[i] += d[i];
  }
  free(d);
}
