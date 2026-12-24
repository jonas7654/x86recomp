#pragma once
// Whether a draw surely covers its whole viewport: two triangles that make up
// one upright rectangle at least as large as it, from their corners in clip
// space. Then what it overwrites everywhere need not be there before it
// (Metal: RECOMP_SKIP_OVERWRITTEN_DEPTH, the full-size copy of a depth buffer
// that the game's own copy goes over at once). And which pixels of a larger
// target a viewport's are. Plain C++: tests/whole_target_test.

#include <cmath>
#include <cstdint>

namespace recomp::gfx {

struct ClipPoint {
  float x, y, z, w;
};

// p: the two triangles' corners, three each, as D3D9 has them: a pixel's
// middle at its upper left corner, so the last ones on the right and below
// are a whole pixel (of w x h) inside, and a rectangle moved half a pixel up
// and left, as games do, still covers them. cull: D3DRS_CULLMODE (1 none, 2
// the clockwise ones left out, 3 the others).
inline bool CoversViewport(const ClipPoint (&p)[6], uint32_t cull, int w, int h) {
  float x[6], y[6], lo[2], hi[2];
  for (int i = 0; i < 6; i++) {
    if (!(p[i].w > 0.0f) || !(p[i].z >= 0.0f) || !(p[i].z <= p[i].w)) return false;  // (clipped, or not a number)
    x[i] = p[i].x / p[i].w, y[i] = p[i].y / p[i].w;
    if (!(x[i] >= -1e6f && x[i] <= 1e6f && y[i] >= -1e6f && y[i] <= 1e6f)) return false;
    if (!i || x[i] < lo[0]) lo[0] = x[i];
    if (!i || x[i] > hi[0]) hi[0] = x[i];
    if (!i || y[i] < lo[1]) lo[1] = y[i];
    if (!i || y[i] > hi[1]) hi[1] = y[i];
  }
  if (lo[0] > -1.0f || hi[1] < 1.0f) return false;
  if (hi[0] < 1.0f - 1.5f / float(w) || lo[1] > -1.0f + 1.5f / float(h)) return false;  // (2 / w: a pixel)
  int missing[2];
  for (int t = 0; t < 2; t++) {
    int c[3];
    for (int k = 0; k < 3; k++) {
      const int i = 3 * t + k;
      if ((x[i] != lo[0] && x[i] != hi[0]) || (y[i] != lo[1] && y[i] != hi[1])) return false;
      c[k] = (x[i] == hi[0] ? 1 : 0) | (y[i] == hi[1] ? 2 : 0);
    }
    if (c[0] == c[1] || c[1] == c[2] || c[0] == c[2]) return false;
    missing[t] = c[0] ^ c[1] ^ c[2];  // (the corners' numbers 0 to 3 together give 0)
    const int a = 3 * t, b = a + 1, d = a + 2;
    const float turn = (x[b] - x[a]) * (y[d] - y[a]) - (y[b] - y[a]) * (x[d] - x[a]);  // > 0: counter-clockwise
    if ((cull == 2 && turn < 0.0f) || (cull == 3 && turn > 0.0f)) return false;
  }
  return (missing[0] ^ missing[1]) == 3;  // each has the corner the other lacks, across the same diagonal
}

// Whether a stencil test passes wherever the buffer holds 0 (func:
// a D3D9 comparison, its (ref & mask) func (stencil & mask)).
inline bool StencilPassesAtZero(uint32_t func, uint32_t ref, uint32_t mask) {
  const uint32_t r = ref & mask & 0xFF;
  switch (func) {
    case 3: case 4: return r == 0;  // EQUAL, LESSEQUAL
    case 5: case 6: return r != 0;  // GREATER, NOTEQUAL
    case 7: case 8: return true;    // GREATEREQUAL, ALWAYS
    default: return false;          // NEVER, LESS
  }
}

// The pixels of a target `scale` times the game's that a rectangle as large
// as the viewport fills, along one axis (at, size: the viewport's, in the
// game's pixels). A corner at x lies in D3D9 on the middle of pixel x: here
// on the one of pixel x * scale, and the first pixel is the next whole one.
struct PixelSpan {
  uint32_t first, end;
};
inline PixelSpan ViewportPixels(uint32_t at, uint32_t size, double scale) {
  auto next = [&](double x) { return uint32_t(std::ceil(x * scale - 1e-3)); };  // (a scale like 4 / 3 is not exact)
  return {next(double(at)), next(double(at) + double(size))};
}

}  // namespace recomp::gfx
