#include "runtime/guest_alloc.h"

#include <algorithm>
#include <cstring>

namespace recomp {

namespace {
constexpr uint64_t kPage = GuestMemory::kPageSize;
uint64_t RoundUp(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }
}  // namespace

// ---- GuestAllocator ------------------------------------------------------

void GuestAllocator::Init(GuestMemory* mem, uint64_t lo, uint64_t hi) {
  mem_ = mem;
  lo_ = lo;
  hi_ = hi;
}

void GuestAllocator::MarkReserved(uint64_t va, uint64_t size) {
  std::lock_guard<std::recursive_mutex> l(mu_);
  regions_[va] = size;
}

bool GuestAllocator::FindLocked(uint64_t va, Region* out) const {
  auto it = regions_.upper_bound(va);
  if (it == regions_.begin()) return false;
  --it;
  if (va - it->first >= it->second) return false;
  out->base = it->first;
  out->size = it->second;
  return true;
}

bool GuestAllocator::Find(uint64_t va, Region* out) const {
  std::lock_guard<std::recursive_mutex> l(mu_);
  return FindLocked(va, out);
}

void GuestAllocator::FreeGap(uint64_t va, uint64_t* base, uint64_t* size) const {
  std::lock_guard<std::recursive_mutex> l(mu_);
  uint64_t start = va & ~(kPage - 1);
  auto next = regions_.upper_bound(start);
  uint64_t end = next == regions_.end() ? hi_ : next->first;
  *base = start;
  *size = end > start ? end - start : 0;
}

uint64_t GuestAllocator::Reserve(uint64_t va, uint64_t size, bool top_down) {
  std::lock_guard<std::recursive_mutex> l(mu_);
  if (!size) return 0;
  size = RoundUp(size, kPage);
  auto fits = [&](uint64_t base) {
    if (base < lo_ || uint64_t(base) + size > hi_) return false;
    auto it = regions_.lower_bound(base);
    if (it != regions_.end() && it->first < base + size) return false;
    if (it != regions_.begin()) {
      auto p = std::prev(it);
      if (uint64_t(p->first) + p->second > base) return false;
    }
    return true;
  };
  if (va) {
    va &= ~(kGranularity - 1);
    if (!fits(va)) return 0;
    regions_[va] = size;
    return va;
  }
  // Walk the gaps between reservations.
  if (!top_down) {
    uint64_t cand = lo_;
    for (auto it = regions_.begin(); it != regions_.end(); ++it) {
      if (uint64_t(it->first) + it->second <= cand) continue;
      if (it->first >= cand && it->first - cand >= size) break;
      cand = RoundUp(it->first + it->second, kGranularity);
    }
    if (!fits(cand)) return 0;
    regions_[cand] = size;
    return cand;
  }
  uint64_t top = hi_;
  for (auto it = regions_.rbegin(); it != regions_.rend(); ++it) {
    uint64_t end = it->first + it->second;
    if (end > top) {
      top = std::min(top, it->first);
      continue;
    }
    if (top - end >= size) break;
    top = it->first;
  }
  if (top < size) return 0;
  uint64_t cand = (top - size) & ~(kGranularity - 1);
  if (!fits(cand)) return 0;
  regions_[cand] = size;
  return cand;
}

bool GuestAllocator::Commit(uint64_t va, uint64_t size, Prot prot) {
  std::lock_guard<std::recursive_mutex> l(mu_);
  Region r;
  if (!FindLocked(va, &r) || uint64_t(va) + size > uint64_t(r.base) + r.size)
    return false;
  // Commit only pages not already committed, so existing data survives
  // (MEM_COMMIT on committed pages is a no-op apart from protection).
  uint64_t s = va & ~(kPage - 1), e = RoundUp(va + size, kPage);
  for (uint64_t p = s; p < e; p += kPage) {
    if (mem_->IsCommitted(p))
      mem_->Protect(p, kPage, prot);
    else
      mem_->Commit(p, kPage, prot);
  }
  return true;
}

bool GuestAllocator::Decommit(uint64_t va, uint64_t size) {
  std::lock_guard<std::recursive_mutex> l(mu_);
  Region r;
  if (!FindLocked(va, &r)) return false;
  mem_->Decommit(va, size);
  return true;
}

bool GuestAllocator::Release(uint64_t base, bool zero) {
  std::lock_guard<std::recursive_mutex> l(mu_);
  auto it = regions_.find(base);
  if (it == regions_.end()) return false;
  mem_->Decommit(base, it->second, zero);
  regions_.erase(it);
  return true;
}

GuestAllocator::Stats GuestAllocator::GetStats() const {
  std::lock_guard<std::recursive_mutex> l(mu_);
  Stats s;
  uint64_t at = lo_;
  auto gap = [&](uint64_t end) {
    if (end <= at) return;
    s.free += end - at;
    s.largest_free = std::max(s.largest_free, end - at);
  };
  for (const auto& [base, size] : regions_) {
    if (base >= hi_) break;
    if (base + size <= lo_) continue;
    gap(base);
    s.reserved += std::min(base + size, hi_) - std::max(base, lo_);
    at = std::max(at, base + size);
  }
  gap(hi_);
  return s;
}

// ---- GuestHeap -------------------------------------------------------------

namespace {
constexpr uint64_t kAlign = 16;
constexpr uint64_t kDefaultSegment = 16u << 20;
}  // namespace

GuestHeap::GuestHeap(GuestAllocator& vm, uint64_t initial_size,
                     uint64_t max_size)
    : vm_(vm), max_size_(max_size) {
  // A growable heap's first segment is a whole one (Grow) when there is a
  // gap for it.
  Grow(RoundUp(max_size ? max_size : initial_size, kPage));
  // Heap handles are guest pointers on Windows; use the first segment base.
  handle_ = segments_.empty() ? 0 : segments_.begin()->first;
}

GuestHeap::~GuestHeap() {
  for (auto& s : segments_) vm_.Release(s.first);
}

bool GuestHeap::Grow(uint64_t need) {
  uint64_t size = RoundUp(std::max(need, kDefaultSegment),
                          GuestAllocator::kGranularity);
  uint64_t base = vm_.Reserve(0, size);
  const uint64_t least = RoundUp(std::max<uint64_t>(need, 1), GuestAllocator::kGranularity);
  if (!base && size > least) {
    // No gap of a whole segment left (a fragmented address space). A
    // growable heap takes the largest gap there is, as long as the request
    // fits, so that small allocations do not add a segment each; a gap
    // that does not start on the reservation granularity loses up to one
    // granule to it. A heap with a maximum size never grows: it takes what
    // it needs and leaves the rest of the gap to the guest.
    if (!max_size_) {
      constexpr uint64_t g = GuestAllocator::kGranularity;
      const uint64_t gap = vm_.GetStats().largest_free & ~(g - 1);
      if (gap >= least && gap < size) base = vm_.Reserve(0, size = gap);
      if (!base && gap >= least + g && gap - g < size) base = vm_.Reserve(0, size = gap - g);
    }
    if (!base) base = vm_.Reserve(0, size = least);
  }
  if (!base) return false;
  // Committing is cheap: host pages are only materialised when touched.
  vm_.Commit(base, size, Prot::RW);
  segments_[base] = size;
  InsertFree(base, size);
  return true;
}

bool GuestHeap::IsSegmentStart(uint64_t addr) const {
  return segments_.count(addr) != 0;
}

void GuestHeap::InsertFree(uint64_t addr, uint64_t size) {
  free_.emplace(addr, size);
  free_by_size_.emplace(size, addr);
}

void GuestHeap::EraseFreeIt(std::map<uint64_t, uint64_t>::iterator it) {
  free_by_size_.erase({it->second, it->first});
  free_.erase(it);
}

uint64_t GuestHeap::Alloc(uint64_t size, bool zero) {
  std::lock_guard<std::mutex> l(mu_);
  uint64_t req = size;
  size = RoundUp(std::max<uint64_t>(size, 1), kAlign);
  auto it = free_by_size_.lower_bound({size, 0});
  if (it == free_by_size_.end()) {
    if (max_size_ || !Grow(size)) return 0;
    it = free_by_size_.lower_bound({size, 0});
  }
  const uint64_t addr = it->second, have = it->first;
  free_by_size_.erase(it);
  free_.erase(addr);
  if (have - size >= kAlign)
    InsertFree(addr + size, have - size);
  else
    size = have;
  used_.emplace(addr, Block{size, req});
  used_bytes_ += size;
  if (zero) std::memset(vm_.mem().ptr(addr), 0, size);
  return addr;
}

bool GuestHeap::Free(uint64_t p) {
  std::lock_guard<std::mutex> l(mu_);
  auto it = used_.find(p);
  if (it == used_.end()) return false;
  uint64_t addr = p, size = it->second.size;
  used_.erase(it);
  used_bytes_ -= size;
  // Coalesce with the following free block, unless it starts a segment.
  auto nx = free_.find(addr + size);
  if (nx != free_.end() && !IsSegmentStart(nx->first)) {
    uint64_t s = nx->second;
    EraseFreeIt(nx);
    size += s;
  }
  // And with the preceding one.
  auto pv = free_.lower_bound(addr);
  if (pv != free_.begin()) {
    --pv;
    if (pv->first + pv->second == addr && !IsSegmentStart(addr)) {
      uint64_t a = pv->first, s = pv->second;
      EraseFreeIt(pv);
      addr = a;
      size += s;
    }
  }
  InsertFree(addr, size);
  return true;
}

uint64_t GuestHeap::ReAlloc(uint64_t p, uint64_t size, bool zero,
                            bool in_place_only) {
  uint64_t old_req, old_size;
  {
    std::lock_guard<std::mutex> l(mu_);
    auto it = used_.find(p);
    if (it == used_.end()) return 0;
    old_req = it->second.requested;
    old_size = it->second.size;
    uint64_t want = RoundUp(std::max<uint64_t>(size, 1), kAlign);
    if (want <= old_size) {  // shrink (keep the block) or same
      it->second.requested = size;
      return p;
    }
    // Try to grow into a following free block.
    auto nx = free_.find(p + old_size);
    if (nx != free_.end() && !IsSegmentStart(nx->first) &&
        old_size + nx->second >= want) {
      uint64_t total = old_size + nx->second;
      EraseFreeIt(nx);
      if (total - want >= kAlign) {
        InsertFree(p + want, total - want);
        total = want;
      }
      used_bytes_ += total - old_size;
      it->second = {total, size};
      if (zero)
        std::memset(vm_.mem().ptr(p + old_req), 0, total - old_req);
      return p;
    }
  }
  if (in_place_only) return 0;
  uint64_t n = Alloc(size, zero);
  if (!n) return 0;
  std::memcpy(vm_.mem().ptr(n), vm_.mem().ptr(p), std::min(old_req, size));
  Free(p);
  return n;
}

GuestHeap::Stats GuestHeap::GetStats() const {
  std::lock_guard<std::mutex> l(mu_);
  Stats s;
  for (const auto& seg : segments_) s.segments += seg.second;
  s.segment_count = segments_.size();
  s.used = used_bytes_;
  if (!free_by_size_.empty()) s.largest_free = free_by_size_.rbegin()->first;
  return s;
}

uint64_t GuestHeap::UsedBytes() const {
  std::lock_guard<std::mutex> l(mu_);
  return used_bytes_;
}

uint64_t GuestHeap::Size(uint64_t p) const {
  std::lock_guard<std::mutex> l(mu_);
  auto it = used_.find(p);
  return it == used_.end() ? UINT64_MAX : it->second.requested;
}

}  // namespace recomp
