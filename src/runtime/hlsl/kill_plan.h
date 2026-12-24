#pragma once
// What a pixel shader's texkills test, as steps to run on the processor, for
// a backend to tell whether a draw may drop a pixel at all: followed from
// float registers, numbers, the pixel's position, colours handed over by
// the vertex shader, and textures, of which either the texel read is known
// (the dither pattern a game fades things in and out by, read at a place
// that follows from the position) or only what all of them have in common
// (the least transparency of a texture). A draw that surely drops nothing
// can take the shader without its texkills, which lets a tile-based GPU
// leave out what the draw hides, and what hides it.
//
// Computed with ranges, rounded outwards wherever a result is not exact: a
// GPU may fuse and reorder, and round as it likes, within them.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace recomp::hlsl {

struct KillPlan {
  // kVarying: varyings[reg]. kNumber: numbers[reg].
  enum File : uint8_t { kTemp, kRegister, kNumber, kPosition, kVarying };
  // kRead: the texel of `sampler`, level 0, at the place in src[0]'s first
  // two components. kTexel: some texel or blend of texels of it, of any
  // level (no source: the place does not follow from anything known).
  enum Op : uint8_t { kMov, kAdd, kSub, kMul, kMad, kMin, kMax, kFrc, kAbs, kCmp, kRead, kTexel, kKill };
  struct Source {
    File file = kTemp;
    uint8_t reg = 0, swizzle = 0xE4;        // two bits a component
    bool absolute = false, negate = false;  // in this order
  };
  struct Step {
    Op op = kMov;
    uint8_t dst = 0, mask = 0xF;  // kKill: dst is what it tests
    uint8_t sampler = 0;
    bool saturate = false;
    uint8_t sources = 0;
    Source src[3];
  };
  struct Varying {
    uint8_t index = 0, lanes = 0;  // COLORn; the lanes used, a bit each
  };
  struct Register {
    uint8_t reg = 0, lanes = 0;
  };
  bool ok = false;  // all of the shader's texkills are in it
  std::vector<Step> steps;
  std::vector<std::array<float, 4>> numbers;
  std::vector<Register> registers;  // the float registers read
  std::vector<Varying> varyings;
  std::vector<uint8_t> reads, texels;  // the samplers of kRead, of kTexel
  uint32_t period = 1;  // everything repeats after so many pixels across and down (a power of two up to 64)
};

struct Range {
  float lo = 0.0f, hi = 0.0f;
  static Range Of(double lo, double hi) {
    Range r{float(lo), float(hi)};
    if (double(r.lo) > lo) r.lo = std::nextafter(r.lo, -std::numeric_limits<float>::infinity());
    if (double(r.hi) < hi) r.hi = std::nextafter(r.hi, std::numeric_limits<float>::infinity());
    return r;
  }
  static Range Any() { return {-std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()}; }
  static Range Abs(Range a) {
    return a.lo >= 0.0f ? a : a.hi <= 0.0f ? -a : Range{0.0f, std::max(-a.lo, a.hi)};
  }
  friend Range operator+(Range a, Range b) { return Of(double(a.lo) + b.lo, double(a.hi) + b.hi); }
  friend Range operator-(Range a) { return {-a.hi, -a.lo}; }
  friend Range operator*(Range a, Range b) {
    const double p[4] = {double(a.lo) * b.lo, double(a.lo) * b.hi, double(a.hi) * b.lo, double(a.hi) * b.hi};
    return Of(*std::min_element(p, p + 4), *std::max_element(p, p + 4));
  }
};

// Whether plan `p` may drop a pixel somewhere, with float registers `c`;
// read(sampler, u, v, out) gives what the four components of that texel may
// be, texel(sampler, lane) a component of any texel, varying(n, lane) one of
// p.varyings[n]. (Sums and products of floats are exact in double but for
// sums of very different sizes, whose error is far below a float's last
// digit. Anything not a number may drop.)
template <class Read, class Texel, class VaryingOf>
bool MayKill(const KillPlan& p, const float (*c)[4], Read&& read, Texel&& texel, VaryingOf&& varying) {
  if (!p.ok) return true;
  for (const KillPlan::Register& r : p.registers)
    for (int l = 0; l < 4; l++)
      if ((r.lanes & (1u << l)) && !std::isfinite(c[r.reg][l])) return true;
  for (uint32_t y = 0; y < p.period; y++)
    for (uint32_t x = 0; x < p.period; x++) {
      Range r[32][4];
      auto lane = [&](const KillPlan::Source& q, int l) {
        const int n = (q.swizzle >> (2 * l)) & 3;
        Range e;
        switch (q.file) {
          case KillPlan::kTemp: e = r[q.reg][n]; break;
          case KillPlan::kRegister: e.lo = e.hi = c[q.reg][n]; break;
          case KillPlan::kNumber: e.lo = e.hi = p.numbers[q.reg][size_t(n)]; break;
          case KillPlan::kPosition: e.lo = e.hi = n == 0 ? float(x) : n == 1 ? float(y) : 0.0f; break;
          case KillPlan::kVarying: e = varying(size_t(q.reg), n); break;
        }
        if (q.absolute) e = Range::Abs(e);
        return q.negate ? -e : e;
      };
      for (const KillPlan::Step& s : p.steps) {
        if (s.op == KillPlan::kKill) {
          for (const Range& v : r[s.dst])
            if (!(v.lo >= 0.0f)) return true;
          continue;
        }
        Range o[4];
        if (s.op == KillPlan::kRead) read(int(s.sampler), lane(s.src[0], 0), lane(s.src[0], 1), o);
        for (int l = 0; l < 4 && s.op != KillPlan::kRead; l++) {
          if (!(s.mask & (1u << l))) continue;
          const Range a = s.sources > 0 ? lane(s.src[0], l) : Range{}, b = s.sources > 1 ? lane(s.src[1], l) : Range{};
          const Range d = s.sources > 2 ? lane(s.src[2], l) : Range{};
          switch (s.op) {
            case KillPlan::kAdd: o[l] = a + b; break;
            case KillPlan::kSub: o[l] = a + -b; break;
            case KillPlan::kMul: o[l] = a * b; break;
            case KillPlan::kMad: o[l] = a * b + d; break;
            case KillPlan::kMin: o[l] = {std::min(a.lo, b.lo), std::min(a.hi, b.hi)}; break;
            case KillPlan::kMax: o[l] = {std::max(a.lo, b.lo), std::max(a.hi, b.hi)}; break;
            case KillPlan::kAbs: o[l] = Range::Abs(a); break;
            case KillPlan::kFrc: {
              const double n = std::floor(double(a.lo));
              o[l] = std::floor(double(a.hi)) == n ? Range::Of(a.lo - n, a.hi - n) : Range{0.0f, 1.0f};
              break;
            }
            case KillPlan::kCmp:
              o[l] = a.lo >= 0.0f ? b : a.hi < 0.0f ? d : Range{std::min(b.lo, d.lo), std::max(b.hi, d.hi)};
              break;
            case KillPlan::kTexel: o[l] = texel(int(s.sampler), l); break;
            default: o[l] = a;
          }
        }
        for (int l = 0; l < 4; l++)
          if (s.mask & (1u << l))
            r[s.dst][l] = s.saturate ? Range{std::clamp(o[l].lo, 0.0f, 1.0f), std::clamp(o[l].hi, 0.0f, 1.0f)} : o[l];
      }
    }
  return false;
}

// What a w x h texture's top level (texels `argb`, A8R8G8B8, 0-1) gives a
// read at (u, v) without filtering: every texel the place may be in, each
// component off by up to `slack` 255ths (a texel compressed again). A place
// exactly at a texel's edge is in the texel that begins there. One outside
// the texture is not followed (anything from 0 to 1).
inline void ReadNearest(const uint32_t* argb, int w, int h, int slack, Range u, Range v, Range out[4]) {
  const double x0 = std::floor(double(u.lo) * w), x1 = std::floor(double(u.hi) * w);
  const double y0 = std::floor(double(v.lo) * h), y1 = std::floor(double(v.hi) * h);
  if (!(x0 >= 0 && y0 >= 0 && x1 < w && y1 < h) || x1 - x0 > 2 || y1 - y0 > 2) {
    for (int l = 0; l < 4; l++) out[l] = {0.0f, 1.0f};
    return;
  }
  int lo[4] = {255, 255, 255, 255}, hi[4] = {};
  for (int y = int(y0); y <= int(y1); y++)
    for (int x = int(x0); x <= int(x1); x++)
      for (int l = 0; l < 4; l++) {
        const int t = int((argb[y * w + x] >> (l == 3 ? 24 : 16 - 8 * l)) & 0xFF);
        lo[l] = std::min(lo[l], t);
        hi[l] = std::max(hi[l], t);
      }
  for (int l = 0; l < 4; l++)
    out[l] = Range::Of(std::max(lo[l] - slack, 0) / 255.0, std::min(hi[l] + slack, 255) / 255.0);
}

}  // namespace recomp::hlsl
