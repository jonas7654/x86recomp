// <ID>_PEEK_PUMP_MIN_MS=x (1..16): PeekMessage runs the host's event loop at
// most once every x ms. Between two runs it only looks at the guest's message
// queue. A program that keeps its window alive while it works may call
// PeekMessage a hundred times in a row, and on iOS / tvOS every run of the
// event loop goes through UIKit's run loop. 0 (default): on every call.
// Header-only so a host test can drive it with a fake clock.
#pragma once

#include <cstdint>
#include <cstdlib>

namespace recomp::pump {

// The interval in ns; 0 for none, also for anything out of range.
inline uint64_t ParseMinNs(const char* e) {
  if (!e || !*e) return 0;
  char* end = nullptr;
  const double ms = std::strtod(e, &end);
  return *end == 0 && ms >= 1 && ms <= 16 ? uint64_t(ms * 1e6) : 0;
}

// One thread's. Due(now) before a run, Ran(now) after it: the time a run
// itself takes is not part of the interval.
class Interval {
 public:
  explicit Interval(uint64_t min_ns) : min_ns_(min_ns) {}
  bool Due(uint64_t now_ns) const { return !ran_ || now_ns - last_ns_ >= min_ns_; }
  void Ran(uint64_t now_ns) {
    ran_ = true;
    last_ns_ = now_ns;
  }

 private:
  uint64_t min_ns_, last_ns_ = 0;
  bool ran_ = false;
};

}  // namespace recomp::pump
