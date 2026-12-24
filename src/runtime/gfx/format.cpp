// Format/FVF/primitive helpers shared by all backends.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
#if defined(__APPLE__) && defined(__aarch64__)
#include <TargetConditionals.h>
#if TARGET_OS_TV || defined(A15_DXT_TEST)
#define A15_DXT 1
#include <arm_neon.h>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <chrono>
#endif
#endif
#include "runtime/gfx/device.h"

namespace recomp::gfx {

uint32_t BitsPerPixel(Format f) {
  switch (f) {
    case Format::X8R8G8B8: case Format::A8R8G8B8: case Format::D24X8:
    case Format::D24S8: case Format::D32:
      return 32;
    case Format::R8G8B8:
      return 24;
    case Format::R5G6B5: case Format::X1R5G5B5: case Format::A1R5G5B5:
    case Format::A4R4G4B4: case Format::X4R4G4B4: case Format::A8L8:
    case Format::D16: case Format::D15S1:
      return 16;
    case Format::R3G3B2: case Format::A8: case Format::L8: case Format::P8:
      return 8;
    case Format::DXT1:
      return 4;
    case Format::DXT2: case Format::DXT3: case Format::DXT4: case Format::DXT5:
      return 8;
    case Format::R16F:
      return 16;
    case Format::G16R16F: case Format::R32F:
      return 32;
    case Format::A16B16G16R16F: case Format::G32R32F:
      return 64;
    case Format::A32B32G32R32F:
      return 128;
    default:
      return 0;
  }
}

bool IsCompressed(Format f) {
  return f == Format::DXT1 || f == Format::DXT2 || f == Format::DXT3 ||
         f == Format::DXT4 || f == Format::DXT5;
}

bool IsFloat(Format f) {
  return f == Format::R16F || f == Format::G16R16F || f == Format::A16B16G16R16F ||
         f == Format::R32F || f == Format::G32R32F || f == Format::A32B32G32R32F;
}

uint32_t RowPitch(Format f, uint32_t width) {
  if (IsCompressed(f)) {
    uint32_t blocks = (width + 3) / 4;
    return blocks * (f == Format::DXT1 ? 8 : 16);
  }
  return width * BitsPerPixel(f) / 8;
}

uint32_t RowCount(Format f, uint32_t height) {
  return IsCompressed(f) ? (height + 3) / 4 : height;
}

namespace {
// Exact lookup tables for (i * 255 / 31) and (i * 255 / 63) — division-free and
// bit-identical to the scalar formulas.
constexpr auto k5to8 = [] {
  std::array<uint8_t, 32> t{};
  for (uint32_t i = 0; i < 32; i++) t[i] = uint8_t(i * 255u / 31u);
  return t;
}();
constexpr auto k6to8 = [] {
  std::array<uint8_t, 64> t{};
  for (uint32_t i = 0; i < 64; i++) t[i] = uint8_t(i * 255u / 63u);
  return t;
}();

// Exact integer division by 3 (x <= 765), 5 (x <= 1275), 7 (x <= 1785).
inline uint32_t Div3(uint32_t x) { return (x * 21846u) >> 16; }
inline uint32_t Div5(uint32_t x) { return (x * 13108u) >> 16; }
inline uint32_t Div7(uint32_t x) { return (x * 9363u) >> 16; }

// Builds the 4-entry packed ARGB palette for one 4x4 colour block.
// When `dxt1` is false, the alpha byte is left 0 so callers can OR in alpha << 24.
inline void ColorPalette(const uint8_t* b, uint32_t pal[4], bool dxt1) {
  const uint32_t c0 = uint32_t(b[0]) | (uint32_t(b[1]) << 8);
  const uint32_t c1 = uint32_t(b[2]) | (uint32_t(b[3]) << 8);
  const uint32_t r0 = k5to8[(c0 >> 11) & 31u];
  const uint32_t g0 = k6to8[(c0 >> 5) & 63u];
  const uint32_t b0 = k5to8[c0 & 31u];
  const uint32_t r1 = k5to8[(c1 >> 11) & 31u];
  const uint32_t g1 = k6to8[(c1 >> 5) & 63u];
  const uint32_t b1 = k5to8[c1 & 31u];
  const uint32_t a = dxt1 ? 0xFF000000u : 0u;
  pal[0] = a | (r0 << 16) | (g0 << 8) | b0;
  pal[1] = a | (r1 << 16) | (g1 << 8) | b1;
  if (!dxt1 || c0 > c1) {
    pal[2] = a | (Div3(2u * r0 + r1) << 16) | (Div3(2u * g0 + g1) << 8) | Div3(2u * b0 + b1);
    pal[3] = a | (Div3(r0 + 2u * r1) << 16) | (Div3(g0 + 2u * g1) << 8) | Div3(b0 + 2u * b1);
  } else {
    pal[2] = a | (((r0 + r1) >> 1) << 16) | (((g0 + g1) >> 1) << 8) | ((b0 + b1) >> 1);
    pal[3] = 0u;
  }
}

inline void Dxt5AlphaPaletteShifted(const uint8_t* b, uint32_t pal[8]) {
  const uint32_t a0 = b[0], a1 = b[1];
  pal[0] = a0 << 24;
  pal[1] = a1 << 24;
  if (a0 > a1) {
    pal[2] = Div7(6u * a0 + 1u * a1) << 24;
    pal[3] = Div7(5u * a0 + 2u * a1) << 24;
    pal[4] = Div7(4u * a0 + 3u * a1) << 24;
    pal[5] = Div7(3u * a0 + 4u * a1) << 24;
    pal[6] = Div7(2u * a0 + 5u * a1) << 24;
    pal[7] = Div7(1u * a0 + 6u * a1) << 24;
  } else {
    pal[2] = Div5(4u * a0 + 1u * a1) << 24;
    pal[3] = Div5(3u * a0 + 2u * a1) << 24;
    pal[4] = Div5(2u * a0 + 3u * a1) << 24;
    pal[5] = Div5(1u * a0 + 4u * a1) << 24;
    pal[6] = 0u;
    pal[7] = 0xFF000000u;
  }
}

inline uint64_t Load48(const uint8_t* p) {
  uint64_t bits = 0;
  std::memcpy(&bits, p, 6);
  return bits;
}

inline uint32_t Load32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
}  // namespace

static void DecodeTables(const uint8_t* src, uint32_t pitch, Format f, int w, int h, uint32_t* out) {
  const bool dxt1 = f == Format::DXT1;
  const bool explicit_alpha = f == Format::DXT2 || f == Format::DXT3;
  const int bw = (w + 3) / 4, bh = (h + 3) / 4;
  const int full_bw = w / 4, full_bh = h / 4;
  const size_t stride = size_t(w);

  if (dxt1) {
    for (int by = 0; by < bh; by++) {
      const uint8_t* row_src = src + size_t(by) * pitch;
      uint32_t* row_out = out + size_t(by * 4) * stride;
      const bool full_y = by < full_bh;
      for (int bx = 0; bx < bw; bx++) {
        const uint8_t* b = row_src + size_t(bx) * 8;
        uint32_t pal[4];
        ColorPalette(b, pal, true);
        uint32_t idx = Load32(b + 4);
        if (full_y && bx < full_bw) {
          uint32_t* dst = row_out + bx * 4;
          for (int y = 0; y < 4; y++) {
            dst[0] = pal[idx & 3u];
            dst[1] = pal[(idx >> 2) & 3u];
            dst[2] = pal[(idx >> 4) & 3u];
            dst[3] = pal[(idx >> 6) & 3u];
            idx >>= 8;
            dst += stride;
          }
        } else {
          const int ymax = std::min(4, h - by * 4);
          const int xmax = std::min(4, w - bx * 4);
          for (int y = 0; y < ymax; y++) {
            uint32_t* dst = row_out + size_t(y) * stride + bx * 4;
            const uint32_t ridx = idx >> (8 * y);
            for (int x = 0; x < xmax; x++) dst[x] = pal[(ridx >> (2 * x)) & 3u];
          }
        }
      }
    }
    return;
  }

  if (explicit_alpha) {
    for (int by = 0; by < bh; by++) {
      const uint8_t* row_src = src + size_t(by) * pitch;
      uint32_t* row_out = out + size_t(by * 4) * stride;
      const bool full_y = by < full_bh;
      for (int bx = 0; bx < bw; bx++) {
        const uint8_t* b = row_src + size_t(bx) * 16;
        uint32_t pal[4];
        ColorPalette(b + 8, pal, false);
        uint32_t idx = Load32(b + 12);
        if (full_y && bx < full_bw) {
          uint32_t* dst = row_out + bx * 4;
          for (int y = 0; y < 4; y++) {
            const uint32_t a0 = b[2 * y], a1 = b[2 * y + 1];
            dst[0] = pal[idx & 3u] | (((a0 & 15u) * 17u) << 24);
            dst[1] = pal[(idx >> 2) & 3u] | (((a0 >> 4) * 17u) << 24);
            dst[2] = pal[(idx >> 4) & 3u] | (((a1 & 15u) * 17u) << 24);
            dst[3] = pal[(idx >> 6) & 3u] | (((a1 >> 4) * 17u) << 24);
            idx >>= 8;
            dst += stride;
          }
        } else {
          const int ymax = std::min(4, h - by * 4);
          const int xmax = std::min(4, w - bx * 4);
          for (int y = 0; y < ymax; y++) {
            uint32_t* dst = row_out + size_t(y) * stride + bx * 4;
            const uint32_t ridx = idx >> (8 * y);
            for (int x = 0; x < xmax; x++) {
              const int i = y * 4 + x;
              const uint32_t a = ((b[i >> 1] >> (4 * (i & 1))) & 15u) * 17u;
              dst[x] = pal[(ridx >> (2 * x)) & 3u] | (a << 24);
            }
          }
        }
      }
    }
    return;
  }

  // DXT4 / DXT5: 3-bit interpolated alpha + 2-bit colour.
  for (int by = 0; by < bh; by++) {
    const uint8_t* row_src = src + size_t(by) * pitch;
    uint32_t* row_out = out + size_t(by * 4) * stride;
    const bool full_y = by < full_bh;
    for (int bx = 0; bx < bw; bx++) {
      const uint8_t* b = row_src + size_t(bx) * 16;
      uint32_t pal[4];
      uint32_t apal[8];
      ColorPalette(b + 8, pal, false);
      Dxt5AlphaPaletteShifted(b, apal);
      uint32_t idx = Load32(b + 12);
      uint64_t abits = Load48(b + 2);
      if (full_y && bx < full_bw) {
        uint32_t* dst = row_out + bx * 4;
        for (int y = 0; y < 4; y++) {
          dst[0] = pal[idx & 3u] | apal[abits & 7u];
          dst[1] = pal[(idx >> 2) & 3u] | apal[(abits >> 3) & 7u];
          dst[2] = pal[(idx >> 4) & 3u] | apal[(abits >> 6) & 7u];
          dst[3] = pal[(idx >> 6) & 3u] | apal[(abits >> 9) & 7u];
          idx >>= 8;
          abits >>= 12;
          dst += stride;
        }
      } else {
        const int ymax = std::min(4, h - by * 4);
        const int xmax = std::min(4, w - bx * 4);
        for (int y = 0; y < ymax; y++) {
          uint32_t* dst = row_out + size_t(y) * stride + bx * 4;
          const uint32_t ridx = idx >> (8 * y);
          const uint64_t rabits = abits >> (12 * y);
          for (int x = 0; x < xmax; x++)
            dst[x] = pal[(ridx >> (2 * x)) & 3u] | apal[(rabits >> (3 * x)) & 7u];
        }
      }
    }
  }
}

namespace {
// One 4x4 colour block into A8R8G8B8 texels; DXT1 has the 3-colour mode
// with transparent black.
template<bool Neon>
void ColorBlock(const uint8_t* b, uint32_t out[16], bool dxt1) {
  const uint32_t c0 = b[0] | b[1] << 8, c1 = b[2] | b[3] << 8;
  uint32_t pal[4][4];  // r, g, b, a
  for (int i = 0; i < 2; i++) {
    const uint32_t c = i ? c1 : c0;
    pal[i][0] = ((c >> 11) & 31) * 255 / 31;
    pal[i][1] = ((c >> 5) & 63) * 255 / 63;
    pal[i][2] = (c & 31) * 255 / 31;
    pal[i][3] = 255;
  }
  if (!dxt1 || c0 > c1) {
    for (int k = 0; k < 3; k++) {
      pal[2][k] = (2 * pal[0][k] + pal[1][k]) / 3;
      pal[3][k] = (pal[0][k] + 2 * pal[1][k]) / 3;
    }
    pal[2][3] = pal[3][3] = 255;
  } else {
    for (int k = 0; k < 3; k++) pal[2][k] = (pal[0][k] + pal[1][k]) / 2, pal[3][k] = 0;
    pal[2][3] = 255;
    pal[3][3] = 0;
  }
  const uint32_t idx = b[4] | b[5] << 8 | b[6] << 16 | uint32_t(b[7]) << 24;
#if defined(A15_DXT)
  if constexpr (Neon) {
    // Pack four BGRA palette entries once, then expand four selectors per row.
    uint32_t colors[4];
    for (int i = 0; i < 4; ++i)
      colors[i] = pal[i][3] << 24 | pal[i][0] << 16 | pal[i][1] << 8 | pal[i][2];
    const auto lut = vreinterpretq_u8_u32(vld1q_u32(colors));
    const int8x16_t shifts = {2,2,2,2, 0,0,0,0, -2,-2,-2,-2, -4,-4,-4,-4};
    const uint8x16_t offsets = {0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3};
    for (int row = 0; row < 4; ++row) {
      auto index = vshlq_u8(vdupq_n_u8(b[4 + row]), shifts);
      auto bytes = vorrq_u8(vandq_u8(index, vdupq_n_u8(12)), offsets);
      vst1q_u32(out + row * 4, vreinterpretq_u32_u8(vqtbl1q_u8(lut, bytes)));
    }
    return;
  }
#endif
  for (int i = 0; i < 16; i++) {
    const uint32_t* p = pal[(idx >> (2 * i)) & 3];
    out[i] = p[3] << 24 | p[0] << 16 | p[1] << 8 | p[2];
  }
}
}  // namespace

template<bool Neon>
static void DecodeBlocks(const uint8_t* src, uint32_t pitch, Format f, int w, int h, uint32_t* out) {
  const bool dxt1 = f == Format::DXT1;
  const bool explicit_alpha = f == Format::DXT2 || f == Format::DXT3;
  const int bw = (w + 3) / 4, bh = (h + 3) / 4, bsize = dxt1 ? 8 : 16;
  for (int by = 0; by < bh; by++) {
    for (int bx = 0; bx < bw; bx++) {
      const uint8_t* b = src + size_t(by) * pitch + size_t(bx) * bsize;
      uint32_t px[16];
      if (dxt1) {
        ColorBlock<Neon>(b, px, true);
      } else {
        ColorBlock<Neon>(b + 8, px, false);
        uint32_t a[16];
        if (explicit_alpha) {  // 4 bits a texel
          for (int i = 0; i < 16; i++) a[i] = ((b[i / 2] >> (4 * (i & 1))) & 15) * 17;
        } else {  // two endpoints and 3-bit indices
          uint32_t pal[8] = {b[0], b[1]};
          if (pal[0] > pal[1]) {
            for (int k = 1; k < 7; k++) pal[k + 1] = ((7 - k) * pal[0] + k * pal[1]) / 7;
          } else {
            for (int k = 1; k < 5; k++) pal[k + 1] = ((5 - k) * pal[0] + k * pal[1]) / 5;
            pal[6] = 0;
            pal[7] = 255;
          }
          uint64_t bits = 0;
          for (int k = 0; k < 6; k++) bits |= uint64_t(b[2 + k]) << (8 * k);
          for (int i = 0; i < 16; i++) a[i] = pal[(bits >> (3 * i)) & 7];
        }
        for (int i = 0; i < 16; i++) px[i] = (px[i] & 0x00FFFFFFu) | a[i] << 24;
      }
      for (int y = 0; y < 4 && by * 4 + y < h; y++)
        for (int x = 0; x < 4 && bx * 4 + x < w; x++)
          out[size_t(by * 4 + y) * w + bx * 4 + x] = px[y * 4 + x];
    }
  }
}

void DecodeDxt(const uint8_t* src, uint32_t pitch, Format f, int w, int h, uint32_t* out) {
#if defined(A15_DXT)
  static const int mode = [] {
    const char* run = std::getenv("GTAIV_TV_BENCH_RUN");
    const char* trial = std::getenv("GTAIV_TV_DXT_TEST");
    if (!run) {
      const char* neon = std::getenv("GTAIV_TV_NEON");
      return neon && !std::strcmp(neon, "1") && std::getenv("GTAIV_TV_PERFORMANCE") ? 3 : 0;
    }
    if (!*run || !trial) return 0;
    return !std::strcmp(trial, "neon") ? 2 : !std::strcmp(trial, "scalar") ? 1 : 0;
  }();
  if (mode == 3) {
    DecodeTables(src, pitch, f, w, h, out);
    return;
  }
  if (mode) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    if (mode == 2) DecodeBlocks<true>(src, pitch, f, w, h, out);
    else DecodeBlocks<false>(src, pitch, f, w, h, out);
    static thread_local unsigned long long ns = 0, blocks = 0, calls = 0;
    ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    blocks += ((w + 3) / 4) * ((h + 3) / 4);
    if (++calls % 512 == 0)
      std::fprintf(stderr, "a15dxt mode=%d calls=%llu blocks=%llu ns=%llu\n", mode, calls, blocks, ns);
    return;
  }
#endif
  DecodeTables(src, pitch, f, w, h, out);
}

uint8_t MinAlpha(const uint8_t* src, uint32_t pitch, Format f, int w, int h) {
  if (!src || w <= 0 || h <= 0) return 0;
  uint32_t lo = 255;
  switch (f) {
    case Format::X8R8G8B8:
    case Format::R8G8B8:
    case Format::R5G6B5:
    case Format::X1R5G5B5:
    case Format::X4R4G4B4:
    case Format::R3G3B2:
    case Format::L8:
      return 255;
    case Format::A8R8G8B8:
      for (int y = 0; y < h && lo; y++) {
        const uint8_t* r = src + size_t(y) * pitch;
        int x = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
        uint8x16_t vmin = vdupq_n_u8(uint8_t(lo));
        for (; x + 16 <= w; x += 16) {
          const uint8x16x4_t px = vld4q_u8(r + size_t(x) * 4);
          vmin = vminq_u8(vmin, px.val[3]);
        }
        lo = vminvq_u8(vmin);
        if (!lo) return 0;
#endif
        for (; x < w; x++) lo = std::min<uint32_t>(lo, r[size_t(x) * 4 + 3]);
      }
      return uint8_t(lo);
    case Format::A8:
      for (int y = 0; y < h && lo; y++) {
        const uint8_t* r = src + size_t(y) * pitch;
        int x = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
        uint8x16_t vmin = vdupq_n_u8(uint8_t(lo));
        for (; x + 16 <= w; x += 16) vmin = vminq_u8(vmin, vld1q_u8(r + x));
        lo = vminvq_u8(vmin);
        if (!lo) return 0;
#endif
        for (; x < w; x++) lo = std::min<uint32_t>(lo, r[x]);
      }
      return uint8_t(lo);
    case Format::A8L8:
      for (int y = 0; y < h && lo; y++) {
        const uint8_t* r = src + size_t(y) * pitch;
        int x = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
        uint8x16_t vmin = vdupq_n_u8(uint8_t(lo));
        for (; x + 16 <= w; x += 16) {
          const uint8x16x2_t px = vld2q_u8(r + size_t(x) * 2);
          vmin = vminq_u8(vmin, px.val[1]);
        }
        lo = vminvq_u8(vmin);
        if (!lo) return 0;
#endif
        for (; x < w; x++) lo = std::min<uint32_t>(lo, r[size_t(x) * 2 + 1]);
      }
      return uint8_t(lo);
    case Format::A1R5G5B5:
      for (int y = 0; y < h; y++) {
        const uint8_t* r = src + size_t(y) * pitch;
        for (int x = 0; x < w; x++)
          if (!(r[size_t(x) * 2 + 1] & 0x80u)) return 0;
      }
      return 255;
    case Format::A4R4G4B4:
      for (int y = 0; y < h && lo; y++) {
        const uint8_t* r = src + size_t(y) * pitch;
        for (int x = 0; x < w; x++) lo = std::min<uint32_t>(lo, uint32_t(r[size_t(x) * 2 + 1] >> 4) * 17u);
      }
      return uint8_t(lo);
    case Format::DXT1: {
      const int bw = (w + 3) / 4, bh = (h + 3) / 4;
      const int full_bw = w / 4, full_bh = h / 4;
      for (int by = 0; by < bh; by++) {
        const uint8_t* row = src + size_t(by) * pitch;
        const bool full_y = by < full_bh;
        for (int bx = 0; bx < bw; bx++) {
          const uint8_t* b = row + size_t(bx) * 8;
          const uint32_t c0 = uint32_t(b[0]) | (uint32_t(b[1]) << 8);
          const uint32_t c1 = uint32_t(b[2]) | (uint32_t(b[3]) << 8);
          if (c0 > c1) continue;  // four colours, all opaque
          const uint32_t idx = Load32(b + 4);
          if (full_y && bx < full_bw) {
            // Any 2-bit index == 0b11 is transparent black.
            if ((idx & (idx >> 1) & 0x55555555u) != 0) return 0;
          } else {
            const int ymax = std::min(4, h - by * 4);
            const int xmax = std::min(4, w - bx * 4);
            for (int y = 0; y < ymax; y++) {
              const uint32_t ridx = idx >> (8 * y);
              for (int x = 0; x < xmax; x++)
                if (((ridx >> (2 * x)) & 3u) == 3u) return 0;
            }
          }
        }
      }
      return 255;
    }
    case Format::DXT2:
    case Format::DXT3: {
      const int bw = (w + 3) / 4, bh = (h + 3) / 4;
      const int full_bw = w / 4, full_bh = h / 4;
      uint32_t lo_nib = 15;
      for (int by = 0; by < bh && lo_nib; by++) {
        const uint8_t* row = src + size_t(by) * pitch;
        const bool full_y = by < full_bh;
        for (int bx = 0; bx < bw && lo_nib; bx++) {
          const uint8_t* b = row + size_t(bx) * 16;
          if (full_y && bx < full_bw) {
#if defined(__aarch64__) || defined(_M_ARM64)
            const uint8x8_t v = vld1_u8(b);
            const uint8x8_t m = vmin_u8(vand_u8(v, vdup_n_u8(0x0Fu)), vshr_n_u8(v, 4));
            lo_nib = std::min<uint32_t>(lo_nib, vminv_u8(m));
#else
            for (int i = 0; i < 8; i++) {
              lo_nib = std::min<uint32_t>(lo_nib, b[i] & 15u);
              lo_nib = std::min<uint32_t>(lo_nib, b[i] >> 4);
            }
#endif
          } else {
            const int ymax = std::min(4, h - by * 4);
            const int xmax = std::min(4, w - bx * 4);
            for (int y = 0; y < ymax; y++)
              for (int x = 0; x < xmax; x++) {
                const int i = y * 4 + x;
                lo_nib = std::min<uint32_t>(lo_nib, (b[i >> 1] >> (4 * (i & 1))) & 15u);
              }
          }
        }
      }
      return uint8_t(lo_nib * 17u);
    }
    case Format::DXT4:
    case Format::DXT5: {
      const int bw = (w + 3) / 4, bh = (h + 3) / 4;
      const int full_bw = w / 4, full_bh = h / 4;
      for (int by = 0; by < bh && lo; by++) {
        const uint8_t* row = src + size_t(by) * pitch;
        const bool full_y = by < full_bh;
        for (int bx = 0; bx < bw && lo; bx++) {
          const uint8_t* b = row + size_t(bx) * 16;
          const uint32_t a0 = b[0], a1 = b[1];
          // 8-entry mode: every palette entry lies in [a1, a0].
          // If a1 >= lo, this block cannot lower `lo` at all!
          if (a0 > a1) {
            if (a1 >= lo) continue;
            uint64_t bits = Load48(b + 2);
            if (full_y && bx < full_bw) {
              // Track which of the 8 indices appear (index 1 is smallest: a1,
              // then 7, 6, 5, 4, 3, 2, 0). Checking a 1-byte bitmask avoids
              // computing the palette unless needed.
              uint32_t used = 0;
              for (int i = 0; i < 16; i++) {
                used |= 1u << (bits & 7u);
                bits >>= 3;
              }
              if (used & (1u << 1)) {
                lo = std::min(lo, a1);
              } else if (used & (1u << 7)) {
                lo = std::min(lo, Div7(a0 + 6u * a1));
              } else if (used & (1u << 6)) {
                lo = std::min(lo, Div7(2u * a0 + 5u * a1));
              } else if (used & (1u << 5)) {
                lo = std::min(lo, Div7(3u * a0 + 4u * a1));
              } else if (used & (1u << 4)) {
                lo = std::min(lo, Div7(4u * a0 + 3u * a1));
              } else if (used & (1u << 3)) {
                lo = std::min(lo, Div7(5u * a0 + 2u * a1));
              } else if (used & (1u << 2)) {
                lo = std::min(lo, Div7(6u * a0 + a1));
              } else if (used & 1u) {
                lo = std::min(lo, a0);
              }
            } else {
              uint32_t used = 0;
              const int ymax = std::min(4, h - by * 4);
              const int xmax = std::min(4, w - bx * 4);
              for (int y = 0; y < ymax; y++)
                for (int x = 0; x < xmax; x++)
                  used |= 1u << ((bits >> (3 * (y * 4 + x))) & 7u);
              if (used & (1u << 1)) lo = std::min(lo, a1);
              else if (used & (1u << 7)) lo = std::min(lo, Div7(a0 + 6u * a1));
              else if (used & (1u << 6)) lo = std::min(lo, Div7(2u * a0 + 5u * a1));
              else if (used & (1u << 5)) lo = std::min(lo, Div7(3u * a0 + 4u * a1));
              else if (used & (1u << 4)) lo = std::min(lo, Div7(4u * a0 + 3u * a1));
              else if (used & (1u << 3)) lo = std::min(lo, Div7(5u * a0 + 2u * a1));
              else if (used & (1u << 2)) lo = std::min(lo, Div7(6u * a0 + a1));
              else if (used & 1u) lo = std::min(lo, a0);
            }
          } else {
            // 6-entry + {0, 255} mode: palette sorted ascending is
            // index 6 (0), 0 (a0), 2, 3, 4, 5, 1 (a1), 7 (255).
            uint64_t bits = Load48(b + 2);
            uint32_t used = 0;
            if (full_y && bx < full_bw) {
              for (int i = 0; i < 16; i++) {
                used |= 1u << (bits & 7u);
                bits >>= 3;
              }
            } else {
              const int ymax = std::min(4, h - by * 4);
              const int xmax = std::min(4, w - bx * 4);
              for (int y = 0; y < ymax; y++)
                for (int x = 0; x < xmax; x++)
                  used |= 1u << ((bits >> (3 * (y * 4 + x))) & 7u);
            }
            if (used & (1u << 6)) return 0;
            if (a0 >= lo) continue;
            if (used & 1u) lo = std::min(lo, a0);
            else if (used & (1u << 2)) lo = std::min(lo, Div5(4u * a0 + a1));
            else if (used & (1u << 3)) lo = std::min(lo, Div5(3u * a0 + 2u * a1));
            else if (used & (1u << 4)) lo = std::min(lo, Div5(2u * a0 + 3u * a1));
            else if (used & (1u << 5)) lo = std::min(lo, Div5(a0 + 4u * a1));
            else if (used & (1u << 1)) lo = std::min(lo, a1);
          }
        }
      }
      return uint8_t(lo);
    }
    default:
      return 0;
  }
}

namespace {
uint32_t Expand(uint32_t v, int bits) {
  // Replicate high bits so 0x1F -> 0xFF exactly.
  v <<= (8 - bits);
  return v | (v >> bits);
}
}  // namespace

uint32_t RawPixel(const uint8_t* p, Format f) {
  switch (BitsPerPixel(f)) {
    case 32: return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
    case 24: return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16;
    case 16: return uint32_t(p[0]) | uint32_t(p[1]) << 8;
    case 8: return p[0];
    default: return 0;
  }
}

void PutRawPixel(uint8_t* p, Format f, uint32_t v) {
  switch (BitsPerPixel(f)) {
    case 32: p[3] = uint8_t(v >> 24); [[fallthrough]];
    case 24: p[2] = uint8_t(v >> 16); [[fallthrough]];
    case 16: p[1] = uint8_t(v >> 8); [[fallthrough]];
    case 8: p[0] = uint8_t(v); break;
    default: break;
  }
}

uint32_t DecodePixel(const uint8_t* p, Format f) {
  uint32_t v = RawPixel(p, f);
  switch (f) {
    case Format::A8R8G8B8: return v;
    case Format::X8R8G8B8: case Format::R8G8B8: return v | 0xFF000000u;
    case Format::R5G6B5:
      return 0xFF000000u | Expand((v >> 11) & 0x1F, 5) << 16 |
             Expand((v >> 5) & 0x3F, 6) << 8 | Expand(v & 0x1F, 5);
    case Format::X1R5G5B5: case Format::A1R5G5B5: {
      uint32_t a = (f == Format::X1R5G5B5 || (v & 0x8000)) ? 0xFF : 0;
      return a << 24 | Expand((v >> 10) & 0x1F, 5) << 16 |
             Expand((v >> 5) & 0x1F, 5) << 8 | Expand(v & 0x1F, 5);
    }
    case Format::A4R4G4B4: case Format::X4R4G4B4: {
      uint32_t a = f == Format::X4R4G4B4 ? 0xFF : ((v >> 12) & 0xF) * 0x11;
      return a << 24 | ((v >> 8) & 0xF) * 0x11 << 16 |
             ((v >> 4) & 0xF) * 0x11 << 8 | (v & 0xF) * 0x11;
    }
    case Format::R3G3B2:
      return 0xFF000000u | ((v >> 5) & 7) * 0x24 << 16 |
             ((v >> 2) & 7) * 0x24 << 8 | (v & 3) * 0x55;
    case Format::A8: return v << 24;
    case Format::L8: return 0xFF000000u | v << 16 | v << 8 | v;
    case Format::A8L8: {
      uint32_t l = v & 0xFF;
      return (v >> 8) << 24 | l << 16 | l << 8 | l;
    }
    default: return 0xFFFF00FFu;  // magenta: unsupported
  }
}

void EncodePixel(uint8_t* p, Format f, uint32_t c) {
  uint32_t a = c >> 24, r = (c >> 16) & 0xFF, g = (c >> 8) & 0xFF, b = c & 0xFF;
  uint32_t v = 0;
  switch (f) {
    case Format::A8R8G8B8: case Format::X8R8G8B8: case Format::R8G8B8: v = c; break;
    case Format::R5G6B5: v = (r >> 3) << 11 | (g >> 2) << 5 | (b >> 3); break;
    case Format::X1R5G5B5: case Format::A1R5G5B5:
      v = (a >= 0x80 ? 0x8000u : 0) | (r >> 3) << 10 | (g >> 3) << 5 | (b >> 3);
      break;
    case Format::A4R4G4B4: case Format::X4R4G4B4:
      v = (a >> 4) << 12 | (r >> 4) << 8 | (g >> 4) << 4 | (b >> 4);
      break;
    case Format::R3G3B2: v = (r >> 5) << 5 | (g >> 5) << 2 | (b >> 6); break;
    case Format::A8: v = a; break;
    case Format::L8: v = (r * 77 + g * 150 + b * 29) >> 8; break;
    case Format::A8L8: v = a << 8 | ((r * 77 + g * 150 + b * 29) >> 8); break;
    default: break;
  }
  PutRawPixel(p, f, v);
}

uint32_t FvfStride(uint32_t fvf) {
  uint32_t s = 0;
  switch (fvf & 0x00E) {
    case 0x002: s = 12; break;  // XYZ
    case 0x004: s = 16; break;  // XYZRHW
    case 0x006: s = 16; break;  // XYZB1
    case 0x008: s = 20; break;
    case 0x00A: s = 24; break;
    case 0x00C: s = 28; break;
    case 0x00E: s = 32; break;
  }
  if ((fvf & 0x400E) == 0x4002) s = 16;  // XYZW (D3D9)
  if (fvf & 0x010) s += 12;  // NORMAL
  if (fvf & 0x020) s += 4;   // RESERVED1 (D3D7) / PSIZE (D3D9)
  if (fvf & 0x040) s += 4;   // DIFFUSE
  if (fvf & 0x080) s += 4;   // SPECULAR
  uint32_t ntex = (fvf >> 8) & 0xF;
  for (uint32_t i = 0; i < ntex; i++) {
    switch ((fvf >> (16 + 2 * i)) & 3) {
      case 0: s += 8; break;
      case 1: s += 12; break;
      case 2: s += 16; break;
      case 3: s += 4; break;
    }
  }
  return s;
}

uint32_t PrimitiveCountFromVertices(uint32_t prim, uint32_t n) {
  switch (prim) {
    case 1: return n;                     // POINTLIST
    case 2: return n / 2;                 // LINELIST
    case 3: return n > 0 ? n - 1 : 0;     // LINESTRIP
    case 4: return n / 3;                 // TRIANGLELIST
    case 5: case 6: return n > 2 ? n - 2 : 0;  // STRIP, FAN
    default: return 0;
  }
}

}  // namespace recomp::gfx
