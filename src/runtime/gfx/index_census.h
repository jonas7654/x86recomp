#pragma once
// Index-order census (RECOMP_INDEX_CENSUS=1): how much a draw's index order
// lets a GPU reuse transformed vertices. For each indexed draw: its
// indices, the distinct vertices they name (the fewest vertex shader runs
// any cache could give) and the misses of a 32-entry FIFO cache (what a
// small post-transform cache gives with this order). Misses near the
// distinct count: the order is already good; near the index count: little
// reuse, and reordering (or a backend that reuses less) costs vertex work.
// A model only: no GPU's real reuse is measured by it. Header-only, no
// platform code.
#include <cstdint>
#include <cstring>
#include <vector>

namespace recomp::gfx {

struct IndexCensus {
  uint64_t indices = 0, distinct = 0, fifo_miss = 0;
  void Add(const IndexCensus& o) {
    indices += o.indices;
    distinct += o.distinct;
    fifo_miss += o.fifo_miss;
  }
};

// Reusable scratch: per vertex, the draw that last saw it and when it was
// last put into the FIFO (in insertions), so a draw costs O(indices).
class IndexCensusCounter {
 public:
  static constexpr uint32_t kFifo = 32;
  static constexpr uint32_t kMaxVertex = 1u << 22;  // larger indices: draw not counted

  // `idx`: `n` indices of `size` bytes (2 or 4). False (nothing counted)
  // for another size or an index past kMaxVertex.
  bool Count(const void* idx, uint32_t n, uint32_t size, IndexCensus* out) {
    if ((size != 2 && size != 4) || !idx) return false;
    if (++draw_ == 0) {  // wrapped: stale stamps could alias
      std::fill(seen_.begin(), seen_.end(), 0);
      draw_ = 1;
    }
    IndexCensus c;
    uint64_t inserts = 0;
    for (uint32_t i = 0; i < n; i++) {
      uint32_t v;
      if (size == 2) {
        uint16_t s;
        std::memcpy(&s, static_cast<const uint8_t*>(idx) + i * 2, 2);
        v = s;
      } else {
        std::memcpy(&v, static_cast<const uint8_t*>(idx) + i * 4, 4);
      }
      if (v >= kMaxVertex) return false;
      if (v >= seen_.size()) {
        seen_.resize(size_t(v) + 1, 0);
        put_.resize(size_t(v) + 1, 0);
      }
      if (seen_[v] != draw_) {
        seen_[v] = draw_;
        c.distinct++;
        put_[v] = ++inserts;
        c.fifo_miss++;
      } else if (inserts - put_[v] >= kFifo) {  // a FIFO hit does not refresh
        put_[v] = ++inserts;
        c.fifo_miss++;
      }
    }
    c.indices = n;
    *out = c;
    return true;
  }

 private:
  uint32_t draw_ = 0;
  std::vector<uint32_t> seen_;
  std::vector<uint64_t> put_;
};

}  // namespace recomp::gfx
