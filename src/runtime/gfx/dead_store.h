#pragma once
// RECOMP_DEAD_STORES: depth and stencil a render pass need not store.
//
// A render pass stores its attachments when it ends, a full-size write to
// memory for each. A depth buffer whose next use is a pass that clears it
// all never has that copy read: storing it is wasted bandwidth (a shadow
// map's depth, cleared before each cascade). The renderer records work for
// its encoding thread, so the game thread sees the future of a pass before
// the encoding thread ends it: a pass opens with its depth's store action
// left open (MTLStoreActionUnknown), and the encoding thread sets it when
// it ends the pass, from what the game thread decided by then.
//
// The decision is conservative. A pass's depth is not stored (dead) only if
//   - the next pass to attach that depth clears all of it (depth, and the
//     stencil too for the stencil's store);
//   - every pass in between leaves it alone: not attached, not sampled by
//     any of their draws (Sampled);
//   - nothing else was recorded between those passes (copies, compute,
//     uploads, the frame's end: anything outside a pass is taken as a use);
//   - the decision is made before the encoding thread ends the pass.
// Anything else stores, the undecided case included.
//
// Plain C++ (no Metal), so it is tested on its own (tests/dead_store_test).
// Game thread: Open, Sampled, Ended. Encoding thread: Decision.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace recomp::gfx {

class DeadStores {
 public:
  // Why a pass's depth was stored (Count: the dead ones, kDead).
  enum Reason : uint8_t { kDead, kWorkBetween, kSampled, kLoaded, kPartial, kCrowded, kManyLights, kReasons };

  struct Stats {
    uint64_t decided[kReasons] = {};
    uint64_t bytes_not_stored = 0;  // depth and stencil bytes of the dead stores
    uint64_t stencil_dead = 0;
  };

  // A render pass opens, after `ops` recorded operations (none of its own
  // yet). depth: its depth attachment (nullptr: none); whole: the pass
  // covers all of it (one level, every colour target at least its size);
  // clear_depth / clear_stencil: its load actions clear them; extra: it
  // draws more than the game's draws first (the many lights' light), taken
  // as a use of everything. depth_bytes / stencil_bytes: the attachment's
  // size, for the statistics. Returns the pass's ticket (0: untracked).
  uint32_t Open(uint64_t ops, const void* depth, bool stencil, bool whole, bool clear_depth, bool clear_stencil,
                bool extra, uint64_t depth_bytes, uint64_t stencil_bytes) {
    for (Pending& p : pending_) {
      if (!p.ticket) continue;
      if (ops != last_end_ops_) Decide(p, kWorkBetween, false);
      else if (extra) Decide(p, kManyLights, false);
      else if (p.sampled) Decide(p, kSampled, false);
      else if (depth == p.depth) {
        if (!clear_depth) Decide(p, kLoaded, false);
        else if (!whole) Decide(p, kPartial, false);
        else Decide(p, kDead, p.stencil && clear_stencil);
      }
    }
    if (!depth) return 0;
    if (++next_ > kTicketMask) next_ = 1;
    open_ = {next_, depth, stencil, false, depth_bytes, stencil_bytes};
    return next_;
  }

  // A draw of the open pass binds texture `t`.
  void Sampled(const void* t) {
    if (!t) return;
    for (Pending& p : pending_)
      if (p.ticket && p.depth == t) p.sampled = true;
  }

  // The open pass's end is recorded; `ops` recorded operations now.
  void Ended(uint64_t ops) {
    last_end_ops_ = ops;
    if (!open_.ticket) return;
    Pending* slot = nullptr;
    for (Pending& p : pending_)
      if (!p.ticket || p.depth == open_.depth) {  // (an older pending pass of the same depth: decided below)
        if (p.ticket) Decide(p, kWorkBetween, false);
        slot = &p;
        break;
      }
    if (!slot) {  // all taken: the oldest stores
      slot = &pending_[0];
      for (Pending& p : pending_)
        if (p.ticket < slot->ticket) slot = &p;
      Decide(*slot, kCrowded, false);
    }
    *slot = open_;
    open_ = {};
  }

  // Encoding thread, before it ends the pass of `ticket`: bit 0 depth not
  // stored, bit 1 stencil not stored; 0 (store both) while undecided.
  uint8_t Decision(uint32_t ticket) const {
    const uint32_t v = slots_[ticket % kSlots].load(std::memory_order_acquire);
    return (v >> 2) == (ticket & kTicketMask) ? uint8_t(v & 3) : 0;
  }

  const Stats& stats() const { return stats_; }

 private:
  static constexpr size_t kPending = 8;
  static constexpr size_t kSlots = 4096;
  static constexpr uint32_t kTicketMask = 0x3FFFFFFFu;

  struct Pending {
    uint32_t ticket = 0;
    const void* depth = nullptr;
    bool stencil = false;
    bool sampled = false;
    uint64_t depth_bytes = 0, stencil_bytes = 0;
  };

  void Decide(Pending& p, Reason r, bool stencil_dead) {
    stats_.decided[r]++;
    if (r == kDead) {
      stats_.bytes_not_stored += p.depth_bytes + (stencil_dead ? p.stencil_bytes : 0);
      if (stencil_dead) stats_.stencil_dead++;
      slots_[p.ticket % kSlots].store((p.ticket << 2) | 1u | (stencil_dead ? 2u : 0u), std::memory_order_release);
    }
    p = {};
  }

  std::array<std::atomic<uint32_t>, kSlots> slots_{};
  std::array<Pending, kPending> pending_{};
  Pending open_{};
  uint32_t next_ = 0;
  uint64_t last_end_ops_ = ~0ull;
  Stats stats_;
};

}  // namespace recomp::gfx
