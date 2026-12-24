#pragma once
// DXT1 (BC1) block -> ASTC 4x4 LDR block, by rewriting bits, no encoder.
//
// The A15 cannot sample BC formats, so DXT1 is expanded to 4 bytes a texel
// on upload. ASTC 4x4 costs 1 byte a texel and the GPU samples it directly.
// Every BC1 block maps onto one ASTC block:
//
//   4-colour (c0 > c1): RGB direct endpoints (CEM 8, 8-bit), 2-bit weights
//     0/21/43/64: endpoints exact, the 1/3 and 2/3 colours within 1-2 of 255.
//   3-colour, no transparent texel: CEM 8, trit weights 0/32/64: exact mid.
//   3-colour with transparent texels: RGBA direct (CEM 12), dual plane with
//     alpha on its own plane, trit weights, 7-bit endpoints (+-1). Alpha is
//     exact (0 or 255); the RGB under alpha 0 is an endpoint, not black.
//
// The endpoints are the reference decoder's (x * 255 / 31, x * 255 / 63), so
// 8-bit cases reproduce them. CEM 8/12 swap endpoints and blue-contract when
// the second endpoint's RGB sum is smaller; the transcoder orders endpoints
// so that never happens and mirrors the weights instead.
//
// Pure functions, no allocation; thread-safe. Verified against astcenc's
// decoder and the Metal sampler in tests/a15_bc1_astc_test.cpp.

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace recomp::gfx::a15 {

namespace bc1astc {

// A 128-bit block as two little-endian words.
struct Bits {
  uint64_t lo = 0, hi = 0;
  void Put(unsigned pos, uint64_t v) {  // v fits below bit 64 - (pos & 63)
    if (pos < 64) {
      lo |= v << pos;
      if (pos && (v >> (64 - pos))) hi |= v >> (64 - pos);
    } else {
      hi |= v << (pos - 64);
    }
  }
};

inline uint64_t Reverse64(uint64_t v) {
#if defined(__clang__)
  return __builtin_bitreverse64(v);
#else
  uint64_t r = 0;
  for (int i = 0; i < 64; ++i) r |= (v >> i & 1) << (63 - i);
  return r;
#endif
}

// Trit packing: the smallest T whose spec decode gives (t0..t4), so unused
// trailing trits leave the truncated high bits zero.
struct TritTable {
  uint8_t t[243];
  constexpr TritTable() : t() {
    bool seen[243] = {};
    for (unsigned T = 0; T < 256; ++T) {
      unsigned C = 0, t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
      if (((T >> 2) & 7) == 7) {
        C = ((T >> 5) & 7) << 2 | (T & 3);
        t4 = t3 = 2;
      } else {
        C = T & 31;
        if (((T >> 5) & 3) == 3) t4 = 2, t3 = T >> 7 & 1;
        else t4 = T >> 7 & 1, t3 = T >> 5 & 3;
      }
      if ((C & 3) == 3) {
        t2 = 2, t1 = C >> 4 & 1;
        t0 = (C >> 3 & 1) << 1 | ((C >> 2 & 1) & ~(C >> 3) & 1);
      } else if ((C >> 2 & 3) == 3) {
        t2 = t1 = 2, t0 = C & 3;
      } else {
        t2 = C >> 4 & 1, t1 = C >> 2 & 3;
        t0 = (C >> 1 & 1) << 1 | ((C & 1) & ~(C >> 1) & 1);
      }
      const unsigned key = t0 + 3 * (t1 + 3 * (t2 + 3 * (t3 + 3 * t4)));
      if (!seen[key]) seen[key] = true, t[key] = uint8_t(T);
    }
  }
};
inline constexpr TritTable kTrits{};

// n (<= 40) trit values (0..2) as an ISE stream of ceil(8n / 5) bits.
inline uint64_t PackTrits(const uint8_t* v, unsigned n) {
  uint64_t out = 0;
  for (unsigned g = 0; g < n; g += 5) {
    unsigned key = 0, mul = 1;
    for (unsigned i = 0; i < 5; ++i, mul *= 3) key += (g + i < n ? v[g + i] : 0) * mul;
    out |= uint64_t(kTrits.t[key]) << (g / 5 * 8);
  }
  return out;  // bits past ceil(8n / 5) are zero by the table's choice
}

// The weight stream (< 64 bits) is stored bit-reversed from bit 127 down.
inline void PutWeights(Bits& block, uint64_t stream) { block.hi |= Reverse64(stream); }

inline void Store(const Bits& b, uint8_t* out) {
  for (int i = 0; i < 8; ++i) out[i] = uint8_t(b.lo >> (8 * i)), out[8 + i] = uint8_t(b.hi >> (8 * i));
}

constexpr uint64_t kMode4x4Quant4 = 0x042;  // 4x4 grid, weights 0..3
constexpr uint64_t kMode4x4Quant3 = 0x051;  // 4x4 grid, trits
constexpr uint64_t kDualPlane = 0x400;
constexpr uint32_t kLanes = 0x55555555u;  // low bit of each 2-bit index

// Header and six 8-bit RGB endpoints (lo, hi) for CEM 8.
inline Bits Rgb8(uint64_t mode, const uint8_t* lo, const uint8_t* hi) {
  Bits b;
  b.lo = mode | uint64_t(8) << 13 | uint64_t(lo[0]) << 17 | uint64_t(hi[0]) << 25 |
         uint64_t(lo[1]) << 33 | uint64_t(hi[1]) << 41 | uint64_t(lo[2]) << 49;
  b.Put(57, hi[2]);
  return b;
}

}  // namespace bc1astc

// Expanded 565 endpoint as the upload decoder computes it.
inline void Bc1Endpoint(uint32_t c, uint8_t rgb[3]) {
  rgb[0] = uint8_t(((c >> 11) & 31) * 255 / 31);
  rgb[1] = uint8_t(((c >> 5) & 63) * 255 / 63);
  rgb[2] = uint8_t((c & 31) * 255 / 31);
}

// One 8-byte BC1 block (D3D DXT1 rules) to one 16-byte ASTC 4x4 block.
inline void Bc1ToAstc4x4(const uint8_t* in, uint8_t* out) {
  using namespace bc1astc;
  const uint32_t c0 = in[0] | in[1] << 8, c1 = in[2] | in[3] << 8;
  const uint32_t idx = in[4] | in[5] << 8 | in[6] << 16 | uint32_t(in[7]) << 24;
  uint8_t e[2][3];
  Bc1Endpoint(c0, e[0]);
  Bc1Endpoint(c1, e[1]);
  // CEM 8/12 keep the order only if sum(second) >= sum(first).
  const bool swap = e[1][0] + e[1][1] + e[1][2] < e[0][0] + e[0][1] + e[0][2];
  const uint8_t* lo = e[swap];
  const uint8_t* hi = e[!swap];
  const uint32_t low = idx & kLanes, high = idx >> 1 & kLanes;
  if (c0 > c1) {
    // BC1 index -> 2-bit weight toward c1: 0 -> 0, 1 -> 3, 2 -> 1 (1/3),
    // 3 -> 2 (2/3), per lane: swap the index bits, xor the low bit.
    uint32_t w = (low << 1 | high) ^ low;
    if (swap) w = ~w;  // 3 - w in every lane
    Bits b = Rgb8(kMode4x4Quant4, lo, hi);
    PutWeights(b, w);
    Store(b, out);
    return;
  }
  // 3-colour mode: 0 -> c0, 1 -> c1, 2 -> midpoint, 3 -> transparent black.
  static constexpr uint8_t kT[4] = {0, 2, 1, 0};
  if (!(low & high)) {
    uint8_t w[16];
    for (unsigned i = 0; i < 16; ++i) {
      const uint8_t t = kT[idx >> (2 * i) & 3];
      w[i] = swap ? 2 - t : t;
    }
    Bits b = Rgb8(kMode4x4Quant3, lo, hi);
    PutWeights(b, PackTrits(w, 16));
    Store(b, out);
    return;
  }
  // Transparent texels: RGBA direct (CEM 12), dual plane with alpha on its
  // own plane, colour and alpha weights interleaved per texel. The 57 bits
  // left hold 7-bit endpoints (bit replication: within 1), alpha 255 then 0.
  unsigned ql[3], qh[3], sl = 0, sh = 0;
  for (int k = 0; k < 3; ++k) {
    ql[k] = lo[k] >> 1, qh[k] = hi[k] >> 1;
    sl += ql[k] << 1 | ql[k] >> 6, sh += qh[k] << 1 | qh[k] >> 6;
  }
  bool mirror = swap;
  if (sh < sl) {  // rounding flipped the order: swap back and mirror colour weights
    for (int k = 0; k < 3; ++k) { const unsigned t = ql[k]; ql[k] = qh[k]; qh[k] = t; }
    mirror = !mirror;
  }
  uint8_t w[32];
  for (unsigned i = 0; i < 16; ++i) {
    const unsigned s = idx >> (2 * i) & 3;
    w[2 * i] = mirror ? 2 - kT[s] : kT[s];
    w[2 * i + 1] = s == 3 ? 2 : 0;
  }
  Bits b;
  b.lo = kMode4x4Quant3 | kDualPlane | uint64_t(12) << 13;
  for (int k = 0; k < 3; ++k) b.Put(17 + 14 * k, ql[k]), b.Put(24 + 14 * k, qh[k]);
  b.Put(59, 127);  // alpha 255, then 0 at bit 66
  const unsigned bits = (8 * 32 + 4) / 5;  // 52
  b.Put(128 - bits - 2, 3);  // colour component selector: alpha
  PutWeights(b, PackTrits(w, 32));
  Store(b, out);
}

// A run of BC1 rows (pitch bytes apart) to tightly packed ASTC rows.
inline void Bc1ToAstcRows(const uint8_t* src, size_t pitch, unsigned blocks_w,
                          unsigned blocks_h, uint8_t* dst) {
  for (unsigned y = 0; y < blocks_h; ++y)
    for (unsigned x = 0; x < blocks_w; ++x)
      Bc1ToAstc4x4(src + y * pitch + x * 8, dst + (size_t(y) * blocks_w + x) * 16);
}

}  // namespace recomp::gfx::a15
