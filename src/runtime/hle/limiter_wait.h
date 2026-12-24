// How the <ID>_FPS_LIMIT frame limiter waits until the next frame may
// start (<ID>_FPS_LIMIT_WAIT):
//   0 (default): SDL_DelayPrecise: 1 ms sleeps in a loop, then a
//      busy-wait for the last part. The polling wakes the thread every
//      1-3.5 ms and the busy-wait keeps a core running.
//   1: one sleep to an absolute deadline (platform::SleepUntilNs: the
//      thread is real-time while it waits and wakes within some tens of
//      microseconds).
//   2: the same deadline without touching the thread's scheduling policy
//      (platform::WaitUntilNs), for a thread that made itself real-time.
//      On a timeshare thread its timer gets coalescing leeway: it woke
//      1-5 ms late on a Mac (tests/limiter_wait_test.cpp), so not for
//      the usual render thread.
// Header-only so a host test can drive it with a fake clock.
#pragma once

#include <cstdint>
#include <cstdlib>

namespace recomp::limiter {

inline int ParseWaitMode(const char* e) {
  if (!e || !*e) return 0;
  const int m = std::atoi(e);
  return m == 1 || m == 2 ? m : 0;
}

// How late the deadline waits woke, reported in windows of `window` waits.
struct WakeStats {
  uint64_t waits = 0, late_sum_ns = 0, late_max_ns = 0, early = 0;
  // Adds one wait's lateness (negative: woke early). True when a window
  // is complete: read the fields, then call Reset.
  bool Add(int64_t late_ns, uint64_t window = 300) {
    waits++;
    if (late_ns < 0) {
      early++;
    } else {
      late_sum_ns += uint64_t(late_ns);
      if (uint64_t(late_ns) > late_max_ns) late_max_ns = uint64_t(late_ns);
    }
    return waits >= window;
  }
  double MeanLateUs() const { return waits ? double(late_sum_ns) / double(waits) / 1e3 : 0.0; }
  void Reset() { *this = WakeStats{}; }
};

// Sleeps `ns` from now on an absolute deadline; returns how late it woke
// (ns, negative if early). `now` gives the clock the deadline is on,
// `sleep_until` waits until that clock reaches its argument.
template <class Now, class SleepUntil>
int64_t WaitFor(uint64_t ns, Now now, SleepUntil sleep_until) {
  const uint64_t t = now() + ns;
  sleep_until(t);
  return int64_t(now() - t);
}

// When the frame after one that started at `now` may start, given the
// previous deadline `next` (0: none) and the interval `limit_ns`.
// Default (catch up): a frame that started less than one interval late
// keeps the grid, so the next one gets less time (a long interval, then
// a short one); later than that, a new grid from now.
// <ID>_FPS_LIMIT_REPHASE=1 (rephase): a frame that started more than
// `slack_ns` late starts a new grid from itself, so every frame gets a
// whole interval and none is cut short to make up for the late one.
inline uint64_t NextStart(uint64_t next, uint64_t now, uint64_t limit_ns, bool rephase,
                          uint64_t slack_ns = 1000000) {
  if (!next) return now + limit_ns;
  if (rephase) return now > next + slack_ns ? now + limit_ns : next + limit_ns;
  return now - next < limit_ns ? next + limit_ns : now + limit_ns;
}

}  // namespace recomp::limiter
