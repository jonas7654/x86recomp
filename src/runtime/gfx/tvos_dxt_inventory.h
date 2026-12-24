#pragma once
#include <cstdint>

namespace recomp::gfx {
// Diagnostic only. One complete source write per mip so far is a necessary
// condition for this conservative cache estimate, not proof of immutability.
struct DxtWrites {
  uint32_t levels_written = 0;
  bool changed = false;
  void Note(int mip, bool whole) {
    if (!whole || mip < 0 || mip >= 32) { changed = true; return; }
    const uint32_t bit = 1u << mip;
    if (levels_written & bit) changed = true;
    levels_written |= bit;
  }
  bool Complete(int levels) const {
    return !changed && levels > 0 && levels <= 32 && levels_written == ((uint64_t{1} << levels) - 1);
  }
};
// 16 bytes per 4x4 ASTC block, rounded for each mip. Not Metal heap size.
inline uint64_t AstcPayload4x4(unsigned w, unsigned h, int levels) {
  uint64_t bytes = 0;
  for (int i = 0; i < levels; ++i) {
    bytes += uint64_t((w + 3) / 4) * ((h + 3) / 4) * 16;
    w = w > 1 ? w / 2 : 1;
    h = h > 1 ? h / 2 : 1;
  }
  return bytes;
}
}  // namespace recomp::gfx
