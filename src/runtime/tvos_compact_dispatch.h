#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace recomp {
// Immutable after registration. Use offsets, never mask away address bits.
// A second pass sizes the fallback before allocation; no dense shadow copy.
template<class Fn> struct CompactDispatch {
  struct Entry { uint32_t offset; Fn fn; };
  std::vector<Fn> aligned;
  std::vector<Entry> extra;
  std::vector<uint32_t> starts;
  uint32_t size = 0;

  template<class Record>
  void Build(uint64_t lo, uint32_t length, const Record* records, uint32_t count) {
    size = length;
    aligned.assign((uint64_t(size) + 15) / 16, nullptr);
    starts.assign((uint64_t(size) + 2047) / 2048 + 1, 0);
    extra.clear();
    for (uint32_t i = 0; i < count; ++i) {
      const uint64_t off = records[i].va - lo;
      if (off >= size) continue;
      if (off & 15) ++starts[(off >> 11) + 1];
      else aligned[off >> 4] = records[i].fn;
    }
    for (size_t i = 1; i < starts.size(); ++i) starts[i] += starts[i-1];
    extra.reserve(starts.back());
    for (uint32_t i = 0; i < count; ++i) {
      const uint64_t off = records[i].va - lo;
      if (off < size && (off & 15)) extra.push_back({uint32_t(off), records[i].fn});
    }
    // Last registration wins, even for unordered duplicates or null entries.
    std::stable_sort(extra.begin(), extra.end(), [](auto a, auto b) { return a.offset < b.offset; });
  }
  Fn Lookup(uint64_t off) const {
    if (off >= size) return nullptr;
    if (!(off & 15)) return aligned[off >> 4];
    const size_t bucket = off >> 11;
    const auto first = extra.begin() + starts[bucket];
    auto it = std::upper_bound(first, extra.begin() + starts[bucket+1], off,
                               [](uint64_t key, const Entry& e) { return key < e.offset; });
    if (it == first) return nullptr;
    --it;
    return it->offset == off ? it->fn : nullptr;
  }
  size_t Payload() const {
    return aligned.size()*sizeof(Fn) + starts.size()*sizeof(uint32_t) + extra.size()*sizeof(Entry);
  }
};
}  // namespace recomp
