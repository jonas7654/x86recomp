// When the scene is to be drawn with fewer pixels because the GPU cannot
// keep up (RECOMP_DYNAMIC_SCALE, the Metal backend): the decision alone, from
// the GPU's busy time of each finished frame.
//
// A GPU with time to spare lowers its clock, so a frame fills much of its
// budget whatever it needs. Hence:
// - smaller: a mean over nearly all of the budget means that no higher clock
//   is left;
// - larger: the time at a smaller size does not tell what the larger one
//   would take. So after a while it is tried: soon if the time is well under
//   the budget, a little later in any case. Each try that does not last makes
//   the next one wait twice as long, so a GPU that stays too slow is asked
//   seldom, and the picture stays calm.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace recomp::gfx {

class DynamicScale {
 public:
  static constexpr int kMost = 4;  // sizes, the full one (0) among them
  struct Rule {
    int sizes = 1;
    double budget_ms = 1000.0 / 30;
    double high = 0.985, low = 0.80;  // of the budget
    int down_frames = 8, up_frames = 30;
    int settle_frames = 3;  // still in flight at the old size when it changes
    double wait_s = 8, most_wait_s = 64;  // at a smaller size before a larger one is tried,
    double late = 2;                      // and after this many times as long in any case
    double calm_s = 30;                   // a try that ends before this has failed
  };

  DynamicScale() = default;
  explicit DynamicScale(const Rule& r) : r_(r), wait_(r.wait_s) {}

  // A finished frame (seconds, milliseconds): the size to draw from now on.
  int Frame(double now, double busy_ms) {
    if (settle_ > 0) return settle_--, size_;
    ring_[size_t(n_++ % kRing)] = busy_ms;
    if (size_ + 1 < r_.sizes && n_ >= r_.down_frames && Mean(r_.down_frames) > r_.high * r_.budget_ms) {
      const double held = now - changed_;
      if (held >= r_.calm_s) wait_ = r_.wait_s;
      else if (tried_) wait_ = std::min(2 * wait_, r_.most_wait_s);
      return Change(now, size_ + 1, false);
    }
    if (size_ > 0 && n_ >= r_.up_frames) {
      const double held = now - changed_;
      if (held >= wait_ && (held >= r_.late * wait_ || Mean(r_.up_frames) < r_.low * r_.budget_ms))
        return Change(now, size_ - 1, true);
    }
    return size_;
  }
  int size() const { return size_; }
  double wait() const { return wait_; }

 private:
  static constexpr int kRing = 64;
  double Mean(int k) const {
    double s = 0;
    for (int i = 1; i <= k; i++) s += ring_[size_t((n_ - i) % kRing)];
    return s / k;
  }
  int Change(double now, int to, bool tried) {
    changed_ = now;
    tried_ = tried;
    n_ = 0;
    settle_ = r_.settle_frames;
    return size_ = to;
  }
  Rule r_;
  std::array<double, kRing> ring_{};
  int64_t n_ = 0;
  int size_ = 0, settle_ = 0;
  double changed_ = 0, wait_ = 4;
  bool tried_ = false;  // the last change was to a larger size
};

}  // namespace recomp::gfx
