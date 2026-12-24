#pragma once
// GPU clock probe (RECOMP_GPU_CLOCK_PROBE=1, with pass timing on): every
// kEvery frames a fixed, scene-independent ALU job runs as its own timed
// compute pass ("clock probe alu" in the pass report and frame log). Its
// time moves only with the GPU's clock (heat, power state), so captures
// can be paired by the clock they really ran at instead of a coarse
// thermal label, and other passes' times can be normalised by it.
// ~17 M dependent FMAs in 8192 threads: 0.17 ms on an M1 (spread under
// 1%), so a few tenths of a millisecond once a second on the A15.
// It runs alone: an event signalled and waited on in the frame's command
// buffer holds it until the frame's work has finished (else it overlaps
// the last passes: its time is shared, and the log, timing a pass from the
// previous one's end, sees zero), and the next frame's first command
// buffers wait for it (Order). That costs the probe frame its overlap with
// the next one, once every kEvery frames.
// Header-only (Objective-C++, Metal).

#import <Metal/Metal.h>

#include "runtime/gfx/gpu_timer.h"

namespace recomp::gfx {

inline constexpr const char* kClockProbeMsl = R"(
#include <metal_stdlib>
using namespace metal;
kernel void clock_probe_cs(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]],
                           uint id [[thread_position_in_grid]]) {
  float a = float(id) * 1e-6, b = a + 0.25, c = a + 0.5, d = a + 0.75;
  for (uint i = 0; i < iters; i++) {
    a = fma(a, 0.999991, 0.000013);
    b = fma(b, 0.999993, 0.000011);
    c = fma(c, 0.999995, 0.000007);
    d = fma(d, 0.999997, 0.000005);
  }
  out[id] = a + b + c + d;
}
)";

struct ClockProbe {
  static constexpr uint32_t kEvery = 30;      // frames between probes
  static constexpr uint32_t kThreads = 8192;  // 32 groups of 256
  static constexpr uint32_t kIters = 512;     // x 4 chains = 2048 FMAs a thread
  id<MTLComputePipelineState> pipe = nil;
  id<MTLBuffer> out = nil;
  id<MTLEvent> event = nil;
  uint64_t value = 0;     // the event's last value
  uint64_t wait_for = 0;  // what the next frame's command buffers wait for (0: none)
  uint32_t frames = 0;

  // False (and the probe stays off) where its shader does not build.
  bool SetUp(id<MTLDevice> dev, NSString** error) {
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kClockProbeMsl) options:nil error:&err];
    if (lib) pipe = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"clock_probe_cs"] error:&err];
    if (pipe) out = [dev newBufferWithLength:kThreads * sizeof(float) options:MTLResourceStorageModePrivate];
    if (out) event = [dev newEvent];
    if (!pipe || !out || !event) {
      if (error) *error = err.localizedDescription;
      pipe = nil;
      return false;
    }
    return true;
  }

  // Encodes the job into `cmd` (as its own timed compute pass) once every
  // kEvery calls; call once a frame on the encoding thread with no
  // encoder open.
  void Frame(id<MTLCommandBuffer> cmd) {
    if (!pipe || ++frames % kEvery) return;
    // Signalled once everything before has finished; nothing after the
    // wait starts before that.
    [cmd encodeSignalEvent:event value:++value];
    [cmd encodeWaitForEvent:event value:value];
    id<MTLComputeCommandEncoder> e = TimedCompute(cmd, "clock probe alu");
    [e setComputePipelineState:pipe];
    [e setBuffer:out offset:0 atIndex:0];
    const uint32_t iters = kIters;
    [e setBytes:&iters length:sizeof iters atIndex:1];
    [e dispatchThreads:MTLSizeMake(kThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    [cmd encodeSignalEvent:event value:++value];
    wait_for = value;
  }

  // The next frame's first command buffers (created after Frame's), held
  // until a probe before them has finished.
  void Order(id<MTLCommandBuffer> a, id<MTLCommandBuffer> b) {
    if (!wait_for) return;
    [a encodeWaitForEvent:event value:wait_for];
    [b encodeWaitForEvent:event value:wait_for];
    wait_for = 0;
  }
};

}  // namespace recomp::gfx
