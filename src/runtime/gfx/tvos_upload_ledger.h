// Upload attribution, observation only. Answers one question: how much of the
// texture upload traffic writes a destination with what it already holds.
//
// Nothing here changes an upload. The caller reports each CPU write; the ledger
// classifies it against the last write of the same subresource:
//   first       no earlier write of this generation's (face, level) is known
//   changed     same region and layout, other bytes
//   same        same region, layout and bytes, compared byte for byte
//   unconfirmed same region, layout and digest, but no bytes to compare with
//               (over budget) or the source may be read later by the GPU
//   other       another region, format or layout: nothing is claimed
//   untracked   the record table is full
// "reload" is counted beside "first": the digest was seen on another texture
// generation. It is a candidate only, never proof of equal content.
//
// A generation is one texture from creation to destruction; ids are reused.
// Only the digest and a bounded, in-memory copy of source bytes are kept. No
// asset bytes are ever logged or written out.
//
// Not thread safe: the caller serialises (the device's lock).
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <list>
#include <unordered_map>
#include <vector>

namespace recomp::gfx::a15 {

enum class UploadPath : uint8_t { Other, Unlock, UpdateTexture, Fill, Count };
enum class Verdict : uint8_t { First, Changed, Same, Unconfirmed, Other, Untracked, Count };

// Sets this thread's path for the uploads that follow; returns the old one.
// Defined by the backend (the callers are in another library).
UploadPath ExchangeUploadPath(UploadPath path);
struct UploadPathScope {
  explicit UploadPathScope(UploadPath p) : old(ExchangeUploadPath(p)) {}
  ~UploadPathScope() { ExchangeUploadPath(old); }
  UploadPathScope(const UploadPathScope&) = delete;
  UploadPathScope& operator=(const UploadPathScope&) = delete;
  UploadPath old;
};

// 64-bit digest of `rows` rows of `row_bytes`, padding between rows excluded.
// A filter, not an identity: equal digests are confirmed byte for byte.
inline uint64_t DigestRows(const uint8_t* src, size_t pitch, size_t row_bytes, size_t rows) {
  constexpr uint64_t kMul = 0x9E3779B97F4A7C15ull, kMul2 = 0xC2B2AE3D27D4EB4Full;
  auto mix = [](uint64_t h, uint64_t v) {
    h += v * kMul2;
    h = (h << 31) | (h >> 33);
    return h * kMul;
  };
  uint64_t a = kMul, b = kMul2, c = ~kMul, d = ~kMul2;
  for (size_t y = 0; y < rows; ++y) {
    const uint8_t* r = src + y * pitch;
    size_t i = 0;
    for (; i + 32 <= row_bytes; i += 32) {
      uint64_t w[4];
      std::memcpy(w, r + i, 32);
      a = mix(a, w[0]);
      b = mix(b, w[1]);
      c = mix(c, w[2]);
      d = mix(d, w[3]);
    }
    for (; i + 8 <= row_bytes; i += 8) {
      uint64_t w;
      std::memcpy(&w, r + i, 8);
      a = mix(a, w);
    }
    if (i < row_bytes) {
      uint64_t w = 0;
      std::memcpy(&w, r + i, row_bytes - i);
      b = mix(b, w);
    }
    // Lanes move on with each row, so equal rows swapped do not cancel.
    const uint64_t t = a;
    a = b;
    b = c;
    c = d;
    d = mix(t, y);
  }
  uint64_t h = mix(mix(mix(mix(uint64_t(row_bytes) * kMul, a), b), c), d);
  h ^= h >> 29;
  h *= kMul2;
  return h ^ (h >> 32);
}

struct UploadWrite {
  uint32_t id = 0;              // texture id (reused after destruction)
  uint32_t face = 0, level = 0;
  int32_t x = 0, y = 0, w = 0, h = 0;  // destination region, texels
  uint32_t format = 0;          // source format
  uint32_t row_bytes = 0, rows = 0, pitch = 0;
  const uint8_t* src = nullptr;
  uint64_t cost_bytes = 0;      // what the upload stages (decoded size)
  uint64_t serial = 0;          // frame
  // False when the GPU reads the source after the call: its bytes at the time
  // of the copy are not known to be the ones seen here.
  bool stable_source = true;
  UploadPath path = UploadPath::Other;
};

struct UploadResult {
  Verdict verdict = Verdict::Untracked;
  bool reload = false;
  uint64_t generation = 0;
  uint64_t frames_since = 0;  // since the last write of the subresource
};

struct UploadTally {
  uint64_t count = 0, cost = 0;
  void Add(uint64_t bytes) {
    ++count;
    cost += bytes;
  }
};

struct UploadPathCounters {
  std::array<UploadTally, size_t(Verdict::Count)> verdict{};
  UploadTally reload;
  uint64_t Writes() const {
    uint64_t n = 0;
    for (const UploadTally& t : verdict) n += t.count;
    return n;
  }
};

struct UploadCounters {
  std::array<UploadPathCounters, size_t(UploadPath::Count)> path{};
  uint64_t observe_ns = 0;      // the ledger's own cost
  uint64_t reused_ids = 0;      // textures created on a destroyed one's id
  uint64_t invalidations = 0;
};

// Running totals across reporting intervals.
inline void Accumulate(UploadCounters& sum, const UploadCounters& add) {
  auto tally = [](UploadTally& a, const UploadTally& b) {
    a.count += b.count;
    a.cost += b.cost;
  };
  for (size_t i = 0; i < sum.path.size(); ++i) {
    for (size_t v = 0; v < sum.path[i].verdict.size(); ++v)
      tally(sum.path[i].verdict[v], add.path[i].verdict[v]);
    tally(sum.path[i].reload, add.path[i].reload);
  }
  sum.observe_ns += add.observe_ns;
  sum.reused_ids += add.reused_ids;
  sum.invalidations += add.invalidations;
}

class UploadLedger {
 public:
  struct Limits {
    size_t max_records = 32768;
    size_t shadow_bytes = size_t{8} << 20;
    size_t max_shadow_entry = size_t{1} << 20;
    size_t history = 8192;
    // Replaceable so tests can force collisions.
    uint64_t (*digest)(const uint8_t*, size_t, size_t, size_t) = &DigestRows;
  };

  UploadLedger() = default;
  explicit UploadLedger(const Limits& limits) : limits_(limits) {}
  UploadLedger(const UploadLedger&) = delete;
  UploadLedger& operator=(const UploadLedger&) = delete;

  void Create(uint32_t id) {
    Texture& t = textures_[id];
    Drop(t);
    t.generation = ++next_generation_;
    if (destroyed_.erase(id)) ++counters_.reused_ids;
  }

  void Destroy(uint32_t id) {
    auto it = textures_.find(id);
    if (it == textures_.end()) return;
    Drop(it->second);
    textures_.erase(it);
    destroyed_[id] = true;
  }

  // The content changed, or may have, by something other than a reported
  // write: nothing earlier can be compared with.
  void Invalidate(uint32_t id) {
    auto it = textures_.find(id);
    if (it == textures_.end()) return;
    Drop(it->second);
    ++counters_.invalidations;
  }

  UploadResult Observe(const UploadWrite& w) {
    const auto start = std::chrono::steady_clock::now();
    const UploadResult result = Classify(w);
    UploadPathCounters& c = counters_.path[size_t(w.path) < size_t(UploadPath::Count) ? size_t(w.path) : 0];
    c.verdict[size_t(result.verdict)].Add(w.cost_bytes);
    if (result.reload) c.reload.Add(w.cost_bytes);
    counters_.observe_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - start).count());
    return result;
  }

  UploadCounters Take() {
    UploadCounters out = counters_;
    counters_ = {};
    return out;
  }

  size_t records() const { return records_; }
  size_t shadow_bytes() const { return shadow_total_; }

 private:
  struct Record;
  using Lru = std::list<Record*>;
  struct Record {
    uint32_t face = 0, level = 0, format = 0, row_bytes = 0, rows = 0;
    int32_t x = 0, y = 0, w = 0, h = 0;
    uint64_t digest = 0, serial = 0;
    bool stable = false;
    std::vector<uint8_t> shadow;  // tightly packed rows; empty: none
    Lru::iterator lru{};
  };
  struct Texture {
    uint64_t generation = 0;
    std::list<Record> records;  // stable addresses for the LRU
  };

  void Release(Record& r) {
    if (r.shadow.empty()) return;
    shadow_total_ -= r.shadow.size();
    lru_.erase(r.lru);
    std::vector<uint8_t>().swap(r.shadow);
  }

  void Drop(Texture& t) {
    for (Record& r : t.records) Release(r);
    records_ -= t.records.size();
    t.records.clear();
  }

  void Keep(Record& r, const UploadWrite& w) {
    const size_t bytes = size_t(w.row_bytes) * w.rows;
    if (!w.stable_source || bytes > limits_.max_shadow_entry || bytes > limits_.shadow_bytes) {
      Release(r);
      return;
    }
    if (r.shadow.size() != bytes) {
      Release(r);
      while (shadow_total_ + bytes > limits_.shadow_bytes) Release(*lru_.back());
      r.shadow.resize(bytes);
      shadow_total_ += bytes;
      lru_.push_front(&r);
      r.lru = lru_.begin();
    } else {
      lru_.splice(lru_.begin(), lru_, r.lru);
    }
    for (uint32_t y = 0; y < w.rows; ++y)
      std::memcpy(r.shadow.data() + size_t(y) * w.row_bytes, w.src + size_t(y) * w.pitch, w.row_bytes);
  }

  static bool EqualShadow(const Record& r, const UploadWrite& w) {
    for (uint32_t y = 0; y < w.rows; ++y)
      if (std::memcmp(r.shadow.data() + size_t(y) * w.row_bytes, w.src + size_t(y) * w.pitch,
                      w.row_bytes))
        return false;
    return true;
  }

  // Whether another generation had these bytes, and remembers that this one
  // has. Bounded, first in first out.
  bool Reload(uint64_t key, uint64_t generation) {
    auto it = history_.find(key);
    if (it != history_.end()) {
      const bool other = it->second != generation;
      it->second = generation;
      return other;
    }
    if (!limits_.history) return false;
    if (order_.size() >= limits_.history) {
      history_.erase(order_.front());
      order_.pop_front();
    }
    history_.emplace(key, generation);
    order_.push_back(key);
    return false;
  }

  UploadResult Classify(const UploadWrite& w) {
    UploadResult out;
    auto it = textures_.find(w.id);
    if (it == textures_.end() || !w.src || !w.row_bytes || !w.rows || w.pitch < w.row_bytes) {
      // An unknown texture or a layout that cannot be read: claim nothing,
      // and forget what this write may have replaced.
      if (it != textures_.end()) Drop(it->second);
      return out;
    }
    Texture& t = it->second;
    out.generation = t.generation;
    Record* r = nullptr;
    for (Record& e : t.records)
      if (e.face == w.face && e.level == w.level) {
        r = &e;
        break;
      }
    const uint64_t digest = limits_.digest(w.src, w.pitch, w.row_bytes, w.rows);
    const uint64_t layout = (uint64_t(w.format) << 48) ^ (uint64_t(w.row_bytes) << 24) ^ w.rows;
    const bool seen = Reload(digest ^ (layout * 0x9E3779B97F4A7C15ull), t.generation);
    if (!r) {
      if (records_ >= limits_.max_records) return out;  // nothing stale: none was kept
      t.records.emplace_back();
      ++records_;
      r = &t.records.back();
      r->face = w.face;
      r->level = w.level;
      out.verdict = Verdict::First;
      out.reload = seen;
    } else {
      out.frames_since = w.serial >= r->serial ? w.serial - r->serial : 0;
      if (r->x != w.x || r->y != w.y || r->w != w.w || r->h != w.h || r->format != w.format ||
          r->row_bytes != w.row_bytes || r->rows != w.rows)
        out.verdict = Verdict::Other;
      else if (r->digest != digest)
        out.verdict = Verdict::Changed;
      else if (!r->stable || !w.stable_source || r->shadow.empty())
        out.verdict = Verdict::Unconfirmed;
      else
        out.verdict = EqualShadow(*r, w) ? Verdict::Same : Verdict::Changed;
    }
    r->x = w.x;
    r->y = w.y;
    r->w = w.w;
    r->h = w.h;
    r->format = w.format;
    r->row_bytes = w.row_bytes;
    r->rows = w.rows;
    r->digest = digest;
    r->serial = w.serial;
    r->stable = w.stable_source;
    Keep(*r, w);
    return out;
  }

  Limits limits_;
  std::unordered_map<uint32_t, Texture> textures_;
  std::unordered_map<uint32_t, bool> destroyed_;  // ids awaiting reuse
  std::unordered_map<uint64_t, uint64_t> history_;
  std::deque<uint64_t> order_;
  Lru lru_;
  size_t records_ = 0, shadow_total_ = 0;
  uint64_t next_generation_ = 0;
  UploadCounters counters_;
};

}  // namespace recomp::gfx::a15
