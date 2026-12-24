#pragma once
#include <cstdint>

namespace recomp::hle {
// Bind the actual watchdog slots, not copies. The signal reader still sees
// the existing TLS symbols. The guard cannot escape its invoking thread.
class WatchdogRefs {
  const char*& name;
  uint64_t& ret;
  int& depth;
  const char* const saved_name;
  const uint64_t saved_ret;
 public:
  WatchdogRefs(const char*& n, uint64_t& r, int& d, const char* next, uint64_t addr) noexcept
      : name(n), ret(r), depth(d), saved_name(n), saved_ret(r) {
    name = next;
    ret = addr;
    ++depth;
  }
  WatchdogRefs(const WatchdogRefs&) = delete;
  WatchdogRefs& operator=(const WatchdogRefs&) = delete;
  ~WatchdogRefs() {
    --depth;
    name = saved_name;
    ret = saved_ret;
  }
};
}  // namespace recomp::hle
