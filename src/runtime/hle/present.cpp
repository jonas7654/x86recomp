// Frame presentation shared by the graphics APIs (ddraw, opengl32).

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <mach/mach.h>
#if TARGET_OS_IOS || TARGET_OS_TV
#include <os/proc.h>
#endif
#endif
#include "runtime/hle/present.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <sys/resource.h>
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <thread>
#include <chrono>
#include <vector>

#include "runtime/hle/user32_window.h"
#include "runtime/log.h"
#include "runtime/perf.h"
#include "runtime/platform.h"
#include "runtime/hle/limiter_wait.h"
#include "runtime/runtime.h"
#include "runtime/watchdog.h"

namespace recomp::hle {

namespace {

// <ID>_HITCH's mark in a CPU profile: 1.5 ms spent here, at the end of each
// long frame, so the frame's window can be found (what the threads did in
// the hitch-length span before it).
[[gnu::noinline]] void HitchMark() {
  const Uint64 end = SDL_GetTicksNS() + 1500000;
  while (SDL_GetTicksNS() < end) {
  }
}

}  // namespace

namespace {

std::mutex g_shot_mu;
std::string g_shot_path;  // RequestShot's, until the next frame saves it

void SaveFrame(gfx::Device& dev, int w, int h, const std::string& path) {
  std::vector<uint8_t> px(size_t(w) * h * 4);
  dev.ReadBackFront({0, 0, w, h}, px.data(), uint32_t(w * 4), gfx::Format::X8R8G8B8);
  // Relative to the working directory (SDL would take a relative path from
  // the app bundle on iOS).
  std::string file = path;
  if (!file.empty() && file[0] != '/') {
    char cwd[1024];
    if (getcwd(cwd, sizeof cwd)) file = std::string(cwd) + "/" + file;
  }
  if (SDL_Surface* surf = SDL_CreateSurfaceFrom(w, h, SDL_PIXELFORMAT_XRGB8888, px.data(), w * 4)) {
    SDL_SaveBMP(surf, file.c_str());
    SDL_DestroySurface(surf);
  }
}

}  // namespace

// <ID>_CPU_THREADS=1: the threads that took the most CPU time (user and
// system) since the last FPS report, by name (or Mach thread id), in ms a
// frame; for finding what keeps a device's CPU busy.
static std::string CpuThreadsNote(size_t frames) {
#if defined(__APPLE__)
  struct Seen { uint64_t ns; std::string name; };
  static std::unordered_map<uint64_t, uint64_t> before;  // thread id -> CPU ns at the last report
  thread_act_array_t list = nullptr;
  mach_msg_type_number_t count = 0;
  if (task_threads(mach_task_self(), &list, &count) != KERN_SUCCESS) return "";
  std::vector<std::pair<uint64_t, Seen>> now;
  for (mach_msg_type_number_t i = 0; i < count; i++) {
    thread_identifier_info_data_t id{};
    mach_msg_type_number_t n = THREAD_IDENTIFIER_INFO_COUNT;
    thread_extended_info_data_t ex{};
    mach_msg_type_number_t m = THREAD_EXTENDED_INFO_COUNT;
    if (thread_info(list[i], THREAD_IDENTIFIER_INFO, reinterpret_cast<thread_info_t>(&id), &n) == KERN_SUCCESS &&
        thread_info(list[i], THREAD_EXTENDED_INFO, reinterpret_cast<thread_info_t>(&ex), &m) == KERN_SUCCESS)
      now.push_back({id.thread_id, {ex.pth_user_time + ex.pth_system_time, std::string(ex.pth_name, strnlen(ex.pth_name, sizeof ex.pth_name))}});
    mach_port_deallocate(mach_task_self(), list[i]);
  }
  vm_deallocate(mach_task_self(), vm_address_t(list), vm_size_t(count) * sizeof *list);
  std::vector<std::pair<uint64_t, std::string>> used;  // ns since the last report, name
  std::unordered_map<uint64_t, uint64_t> next;
  for (const auto& [tid, seen] : now) {
    next[tid] = seen.ns;
    auto it = before.find(tid);
    const uint64_t d = seen.ns - (it != before.end() && it->second <= seen.ns ? it->second : 0);
    char label[80];
    std::snprintf(label, sizeof label, "%s#%llx", seen.name.c_str(), (unsigned long long)tid);
    used.push_back({d, label});
  }
  const bool first = before.empty();
  before.swap(next);
  if (first || !frames) return "";
  std::sort(used.begin(), used.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  std::string out = "cpu threads (ms a frame):";
  uint64_t rest = 0;
  for (size_t i = 0; i < used.size(); i++) {
    if (i < 10) {
      char t[112];
      std::snprintf(t, sizeof t, " %s %.1f", used[i].second.c_str(), double(used[i].first) / 1e6 / double(frames));
      out += t;
    } else {
      rest += used[i].first;
    }
  }
  char t[64];
  std::snprintf(t, sizeof t, "; %zu others %.1f", used.size() > 10 ? used.size() - 10 : 0, double(rest) / 1e6 / double(frames));
  return out + t;
#else
  (void)frames;
  return "";
#endif
}

// <ID>_SAMPLE=name[,name...]: a sampling CPU profiler for the threads whose
// names contain one of the names (e.g. RenderThread). About 1000 times a
// second each such thread that is running (not waiting) is stopped, its pc
// and the return addresses of up to 15 frames (frame pointers, inside its
// stack) copied, and it is resumed; nothing is allocated while it is
// stopped (it may hold the allocator's lock). Every 10 s the hottest
// addresses are logged as image+offset (offline: atos against the build's
// binaries), where the time is spent (leaf) and inclusive (any frame).
#if defined(__APPLE__) && defined(__arm64__)
namespace {
struct Sampled {
  std::unordered_map<uintptr_t, uint32_t> leaf, incl;
  uint64_t samples = 0, stopped = 0;
};

std::string SampleTop(const std::unordered_map<uintptr_t, uint32_t>& m, size_t n) {
  std::vector<std::pair<uint32_t, uintptr_t>> v;
  v.reserve(m.size());
  for (const auto& [a, k] : m) v.push_back({k, a});
  std::sort(v.begin(), v.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
  std::string out;
  for (size_t i = 0; i < v.size() && i < n; i++) {
    Dl_info info{};
    char t[160];
    if (dladdr(reinterpret_cast<void*>(v[i].second), &info) && info.dli_fbase) {
      const char* f = info.dli_fname ? std::strrchr(info.dli_fname, '/') : nullptr;
      std::snprintf(t, sizeof t, " %s+0x%llx %u", f ? f + 1 : "?",
                    (unsigned long long)(v[i].second - uintptr_t(info.dli_fbase)), v[i].first);
    } else {
      std::snprintf(t, sizeof t, " 0x%llx %u", (unsigned long long)v[i].second, v[i].first);
    }
    out += t;
  }
  return out;
}

void SamplerLoop(std::vector<std::string> names) {
  platform::SetThreadName("recomp-sampler");
  std::unordered_map<uint64_t, Sampled> by;  // by thread id
  std::unordered_map<uint64_t, std::string> label;
  const thread_act_t self = mach_thread_self();
  uint64_t next_report = platform::MonotonicNs() + 10000000000ull, next_list = 0;
  std::vector<std::pair<thread_act_t, uint64_t>> watched;  // send rights we hold
  for (;;) {
    const uint64_t now = platform::MonotonicNs();
    if (now >= next_list) {  // who to watch, once a second (threads come and go)
      for (auto& w : watched) mach_port_deallocate(mach_task_self(), w.first);
      watched.clear();
      thread_act_array_t list = nullptr;
      mach_msg_type_number_t count = 0;
      if (task_threads(mach_task_self(), &list, &count) == KERN_SUCCESS) {
        for (mach_msg_type_number_t i = 0; i < count; i++) {
          thread_extended_info_data_t ex{};
          mach_msg_type_number_t m = THREAD_EXTENDED_INFO_COUNT;
          thread_identifier_info_data_t id{};
          mach_msg_type_number_t n = THREAD_IDENTIFIER_INFO_COUNT;
          bool keep = false;
          if (list[i] != self &&
              thread_info(list[i], THREAD_EXTENDED_INFO, reinterpret_cast<thread_info_t>(&ex), &m) == KERN_SUCCESS &&
              thread_info(list[i], THREAD_IDENTIFIER_INFO, reinterpret_cast<thread_info_t>(&id), &n) == KERN_SUCCESS) {
            const std::string name(ex.pth_name, strnlen(ex.pth_name, sizeof ex.pth_name));
            for (const std::string& want : names)
              if (!want.empty() && name.find(want) != std::string::npos) keep = true;
            if (keep) {
              watched.push_back({list[i], id.thread_id});
              label[id.thread_id] = name;
            }
          }
          if (!keep) mach_port_deallocate(mach_task_self(), list[i]);
        }
        vm_deallocate(mach_task_self(), vm_address_t(list), vm_size_t(count) * sizeof *list);
      }
      next_list = now + 1000000000ull;
    }
    for (const auto& [th, tid] : watched) {
      thread_basic_info_data_t bi{};
      mach_msg_type_number_t bn = THREAD_BASIC_INFO_COUNT;
      if (thread_info(th, THREAD_BASIC_INFO, reinterpret_cast<thread_info_t>(&bi), &bn) != KERN_SUCCESS) continue;
      Sampled& s = by[tid];  // (allocates here, before the thread is stopped)
      s.samples++;
      if (bi.run_state != TH_STATE_RUNNING) continue;
      pthread_t pt = pthread_from_mach_thread_np(th);
      if (!pt) continue;
      const uintptr_t top = uintptr_t(pthread_get_stackaddr_np(pt));
      const uintptr_t bottom = top - pthread_get_stacksize_np(pt);
      uintptr_t frames[16];
      int nf = 0;
      if (thread_suspend(th) != KERN_SUCCESS) continue;
      arm_thread_state64_t st{};
      mach_msg_type_number_t sn = ARM_THREAD_STATE64_COUNT;
      if (thread_get_state(th, ARM_THREAD_STATE64, reinterpret_cast<thread_state_t>(&st), &sn) == KERN_SUCCESS) {
        frames[nf++] = uintptr_t(arm_thread_state64_get_pc(st));
        uintptr_t fp = uintptr_t(arm_thread_state64_get_fp(st));
        while (nf < 16 && fp >= bottom && fp + 16 <= top && (fp & 7) == 0) {
          const uintptr_t* rec = reinterpret_cast<const uintptr_t*>(fp);
          const uintptr_t ret = rec[1], up = rec[0];
          if (!ret) break;
          frames[nf++] = ret - 4;  // the call, not the instruction after it
          if (up <= fp) break;
          fp = up;
        }
      }
      thread_resume(th);
      if (!nf) continue;
      s.stopped++;
      s.leaf[frames[0]]++;
      for (int i = 0; i < nf; i++) {
        bool seen = false;  // once a sample (recursion)
        for (int j = 0; j < i; j++) seen |= frames[j] == frames[i];
        if (!seen) s.incl[frames[i]]++;
      }
    }
    if (now >= next_report) {
      for (auto& [tid, s] : by) {
        if (!s.samples) continue;
        WarnF("sample: %s#%llx %llu samples, %llu running; leaf:%s\n", label[tid].c_str(), (unsigned long long)tid,
              (unsigned long long)s.samples, (unsigned long long)s.stopped, SampleTop(s.leaf, 40).c_str());
        WarnF("sample: %s#%llx inclusive:%s\n", label[tid].c_str(), (unsigned long long)tid,
              SampleTop(s.incl, 60).c_str());
        s = Sampled{};
      }
      next_report = now + 10000000000ull;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(1000));
  }
}
}  // namespace
#endif

static void StartSampler() {
#if defined(__APPLE__) && defined(__arm64__)
  static bool started = false;
  if (started) return;
  started = true;
  const char* e = Env("SAMPLE");
  if (!e || !*e) return;
  std::vector<std::string> names;
  for (const char* p = e; *p;) {
    const char* q = std::strchr(p, ',');
    names.emplace_back(p, q ? size_t(q - p) : std::strlen(p));
    if (!q) break;
    p = q + 1;
  }
  WarnF("sample: sampling threads named like %s, about 1000 times a second\n", e);
  std::thread(SamplerLoop, std::move(names)).detach();
#endif
}

// The process's memory for the FPS report: its footprint (what the system
// counts against it) and, on iOS and tvOS, how much more it may take before
// it is killed.
static std::string MemoryNote() {
#if defined(__APPLE__)
  task_vm_info_data_t vm{};
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &n) !=
      KERN_SUCCESS)
    return "";
  char buf[96];
#if TARGET_OS_IOS || TARGET_OS_TV
  std::snprintf(buf, sizeof buf, "; footprint %llu MB, %zu MB left",
                (unsigned long long)(vm.phys_footprint >> 20), os_proc_available_memory() >> 20);
#else
  std::snprintf(buf, sizeof buf, "; footprint %llu MB", (unsigned long long)(vm.phys_footprint >> 20));
#endif
  return buf;
#else
  return "";
#endif
}

std::atomic<uint64_t> g_peek_messages{0};

void RequestShot(const std::string& path) {
  std::lock_guard<std::mutex> l(g_shot_mu);
  g_shot_path = path;
}

// Dev aid: <ID>_SHOT_EVERY=N saves every Nth presented frame (from frame
// <ID>_SHOT_FROM on) as $<ID>_SHOT_DIR/frame_NNNNN.bmp (default dir: current
// directory).
void PresentFrame(gfx::Device& dev, int w, int h) {
  static const int every = [] {
    const char* e = Env("SHOT_EVERY");
    return e ? std::atoi(e) : 0;
  }();
  static const int from = [] {
    const char* e = Env("SHOT_FROM");
    return e ? std::atoi(e) : 0;
  }();
  dev.Present();
  // <ID>_FPS_LIMIT=n: at most n frames a second (the next frame starts no
  // sooner than 1/n s after the last one did).
  static const double limit_ns = [] {
    const char* e = Env("FPS_LIMIT");
    const double n = e ? std::atof(e) : 0.0;
    return n > 0 ? 1e9 / n : 0.0;
  }();
  if (limit_ns > 0) {
    static Uint64 next = 0;
    Uint64 now = SDL_GetTicksNS();
    // <ID>_FPS_LIMIT_WAIT (limiter_wait.h): 1 or 2 wait on one absolute
    // deadline instead of SDL_DelayPrecise's polling and busy-wait.
    static const int wait_mode = limiter::ParseWaitMode(Env("FPS_LIMIT_WAIT"));
    static limiter::WakeStats wake;
    static bool announced = false;
    if (next > now) {
      if (wait_mode) {
        if (!announced) WarnF("present: FPS limit waits on a deadline (mode %d)\n", wait_mode);
        announced = true;
        const int64_t late = limiter::WaitFor(next - now, platform::MonotonicNs,
                                              wait_mode == 1 ? platform::SleepUntilNs : platform::WaitUntilNs);
        if (wake.Add(late)) {
          WarnF("present: limiter woke %.0f us late on average, %.0f us at most, %llu early (%llu waits)\n",
                wake.MeanLateUs(), double(wake.late_max_ns) / 1e3, (unsigned long long)wake.early,
                (unsigned long long)wake.waits);
          wake.Reset();
        }
      } else {
        SDL_DelayPrecise(next - now);
      }
      now = SDL_GetTicksNS();
    }
    // <ID>_FPS_LIMIT_REPHASE=1: limiter::NextStart's rephase.
    static const bool rephase = [] {
      const char* e = Env("FPS_LIMIT_REPHASE");
      const bool on = e && *e == '1';
      if (on) WarnF("present: FPS limit starts a new grid after a late frame\n");
      return on;
    }();
    next = limiter::NextStart(next, now, Uint64(limit_ns), rephase);
  }
  // Shots after presenting: the front buffer holds the frame as shown.
  static int frame = 0;
  frame++;
  if (every > 0 && frame >= from && frame % every == 0) {
    const char* dir = Env("SHOT_DIR");
    char path[512];
    std::snprintf(path, sizeof path, "%s/frame_%05d.bmp", dir ? dir : ".", frame);
    SaveFrame(dev, w, h, path);
  }
  std::string requested;
  {
    std::lock_guard<std::mutex> l(g_shot_mu);
    requested.swap(g_shot_path);
  }
  if (!requested.empty()) SaveFrame(dev, w, h, requested);
  // Loading screens present without pumping messages; keep answering the
  // window system (compositor pings) so the window does not look hung.
  // Events are only queued for the game, as Windows would.
  PumpHostEvents();
  WatchdogFrame();
  // <ID>_HITCH=ms: report frames that took longer than that.
  static const double hitch_ms = [] {
    const char* e = Env("HITCH");
    return e ? std::atof(e) : 0.0;
  }();
  if (hitch_ms > 0) {
    static Uint64 last = 0, start = 0;
    Uint64 now = SDL_GetTicksNS();
    if (!start) start = now;
    double dt = last ? (now - last) / 1e6 : 0;
    if (dt > hitch_ms) {
      WarnF("hitch: frame %d took %.1f ms (t=%.2f s)\n", frame, dt,
            (now - start) / 1e9);
      HitchMark();
    }
    last = now;
  }
  // <ID>_FPS_REPORT=s: every s seconds, the frame rate and the spread of
  // frame intervals.
  static const double report_s = [] {
    const char* e = Env("FPS_REPORT");
    return e ? std::atof(e) : 0.0;
  }();
  if (perf::On()) {
    static uint64_t last = 0;
    const uint64_t now = platform::MonotonicNs();
    if (!last) last = now;
    if (now - last >= 2000000000u) {
      const std::string st = dev.TakePerfStats();
      if (!st.empty()) WarnF("gfx: perf: %s\n", st.c_str());
      last = now;
    }
  }
  StartSampler();
  if (report_s > 0) {
    static Uint64 last = 0, first = 0, t0 = 0;
    static std::vector<double> dts;
    Uint64 now = SDL_GetTicksNS();
    if (!t0) t0 = now;
    if (last) dts.push_back((now - last) / 1e6);
    if (!first) first = now;
    last = now;
    if ((now - first) / 1e9 >= report_s && !dts.empty()) {
      std::sort(dts.begin(), dts.end());
      auto q = [&](double p) { return dts[size_t(p * double(dts.size() - 1) + 0.5)]; };
      static uint64_t peeks_before = 0;
      const uint64_t peeks = g_peek_messages.load(std::memory_order_relaxed);
      const double gpu = dev.TakeGpuFrameMs();
      char gpu_text[64] = "";
      if (gpu >= 0) {
        const int64_t mem = dev.GpuAllocatedBytes();
        int n = std::snprintf(gpu_text, sizeof gpu_text, "; GPU %.2f ms a frame", gpu);
        if (mem >= 0) std::snprintf(gpu_text + n, sizeof gpu_text - n, ", %lld MB", (long long)(mem >> 20));
        static const bool detail = [] {  // <ID>_GPU_MEMORY=1: what that memory is, on its own line
          const char* e = Env("GPU_MEMORY");
          return e && *e == '1';
        }();
        if (detail) WarnF("gfx memory: %s\n", dev.GpuMemoryText().c_str());
      }
      double sm, s99, smax;
      char shown_text[80] = "";
      if (dev.TakeShownIntervals(&sm, &s99, &smax))
        std::snprintf(shown_text, sizeof shown_text, "; shown ms: median %.2f p99 %.2f max %.2f",
                      sm, s99, smax);
      double lm, l99;
      char lat_text[64] = "";
      if (dev.TakePresentLatency(&lm, &l99))
        std::snprintf(lat_text, sizeof lat_text, "; present to display ms: median %.1f p99 %.1f", lm, l99);
      // The process's CPU time (all its threads, user and system) since the
      // last report: a frame's share, and the cores it kept busy on average.
      // On a device whose CPU and GPU share one power and heat budget, this
      // is what the CPU adds to the heat.
      char cpu_text[64] = "";
      {
        static double cpu_before = -1;
        rusage ru{};
        if (getrusage(RUSAGE_SELF, &ru) == 0) {
          const double cpu = double(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) +
                             double(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) / 1e6;
          if (cpu_before >= 0)
            std::snprintf(cpu_text, sizeof cpu_text, "; CPU %.1f ms a frame, %.2f cores",
                          (cpu - cpu_before) * 1e3 / double(dts.size()), (cpu - cpu_before) / ((now - first) / 1e9));
          cpu_before = cpu;
        }
      }
      WarnF("fps: %.2f at t=%.1f s (interval ms: min %.3f p1 %.3f median %.3f p99 %.3f max %.3f; "
            "%.1f PeekMessage a frame%s%s%s%s%s)\n",
            dts.size() / ((now - first) / 1e9), (now - t0) / 1e9, dts.front(), q(0.01),
            q(0.5), q(0.99), dts.back(), double(peeks - peeks_before) / double(dts.size()),
            gpu_text, shown_text, lat_text, MemoryNote().c_str(), cpu_text);
      static const bool threads = [] {
        const char* e = Env("CPU_THREADS");
        return e && *e == '1';
      }();
      if (threads) {
        const std::string t = CpuThreadsNote(dts.size());
        if (!t.empty()) WarnF("%s\n", t.c_str());
      }
      peeks_before = peeks;
      dts.clear();
      first = now;
    }
  }
}

gfx::Backend GfxBackend() {
  static const gfx::Backend b = [] {
    const char* e = Env("GFX");
    if (e && !std::strcmp(e, "gpu")) return gfx::Backend::Gpu;
#if defined(__APPLE__)
    if (e && !std::strcmp(e, "metal")) return gfx::Backend::Metal;
#endif
    if (e && !std::strcmp(e, "d3d9")) {
#ifdef RECOMP_HAVE_D3D9
      return gfx::Backend::D3D9;
#else
      FatalF("graphics backend d3d9 is not in this build (no dxvk-native)");
#endif
    }
    if (e && *e) FatalF("unknown graphics backend '%s' (d3d9, gpu or metal)", e);
    return gfx::Backend::Gpu;
  }();
  return b;
}

uint64_t GfxWindowFlags() {
  switch (GfxBackend()) {
    case gfx::Backend::D3D9:
      return SDL_WINDOW_VULKAN;  // dxvk's SDL3 WSI makes a Vulkan surface
    case gfx::Backend::Metal:
      return SDL_WINDOW_METAL;
    case gfx::Backend::Gpu:
#if defined(__APPLE__)
      return SDL_WINDOW_METAL;
#else
      return SDL_WINDOW_VULKAN;
#endif
  }
  return 0;
}

std::unique_ptr<gfx::Device> CreateGfxDevice(SDL_Window* w) {
  std::unique_ptr<gfx::Device> d = gfx::CreateDevice(GfxBackend(), w);
  if (!d) FatalF("cannot create the graphics device");
  const char* aa = Env("AA");
  d->SetPostAntialiasing(aa ? *aa && *aa != '0' : Game().post_aa);
  if (perf::On()) d->EnablePerfStats();
  const char* aniso = Env("ANISO");
  d->SetMinAnisotropy(aniso ? std::atoi(aniso) : Game().anisotropy);
  d->SetDepthFromW(Game().wvp_register, Game().depth_planes);
  // <ID>_RT=off|on|shadows|reflections (default off): ray tracing, where
  // the GPU has it (any but off keeps the scene of each frame; what rays
  // are traced for, the modes say); <ID>_RT_DEBUG=off|normals|instances|
  // shadowmask|reflections: a view of what the rays hit, or of the traced
  // shadow mask or reflections, over each frame; <ID>_RT_SHADOW_LOG=1: the
  // traced shadows' diagnostics every 120 frames; <ID>_RT_LIGHT_MASKS=n:
  // local lights' shadow masks traced at most per frame (default 8);
  // <ID>_RT_DENOISE=1: the lit scene denoised (RayTracing::denoise; off by
  // default); <ID>_RT_MANY_LIGHTS=off|add|only: the local lights lit by the
  // device with ray-traced shadows, over the game's own default
  // (GameConfig::ray_many_lights' mode; RayTracing::many_lights: added to the
  // game's light volumes, or in their place; off unless the game says).
  using RayTracing = gfx::Device::RayTracing;
  RayTracing rt;
  rt.world_register = Game().world_register;
  rt.filter = Game().ray_draw_filter;
  rt.alpha_source = Game().ray_alpha_source;
  rt.albedo_source = Game().ray_albedo_source;
  rt.other_passes = Game().ray_other_pass_casters;
  rt.other_color_passes = Game().ray_other_color_passes;
  if (const char* e = Env("RT")) {
    if (!std::strcmp(e, "on")) rt.mode = RayTracing::Mode::On;
    else if (!std::strcmp(e, "shadows")) rt.mode = RayTracing::Mode::Shadows;
    else if (!std::strcmp(e, "reflections")) rt.mode = RayTracing::Mode::Reflections;
    else if (std::strcmp(e, "off")) WarnF("gfx: RT=%s: not off, on, shadows or reflections, so off\n", e);
  }
  if (const char* e = Env("RT_DEBUG")) {
    if (!std::strcmp(e, "normals")) rt.debug = RayTracing::Debug::Normals;
    else if (!std::strcmp(e, "instances")) rt.debug = RayTracing::Debug::Instances;
    else if (!std::strcmp(e, "shadowmask")) rt.debug = RayTracing::Debug::ShadowMask;
    else if (!std::strcmp(e, "reflections")) rt.reflection_view = true;
    else if (std::strcmp(e, "off"))
      WarnF("gfx: RT_DEBUG=%s: not off, normals, instances, shadowmask or reflections, so off\n", e);
    if ((rt.debug != RayTracing::Debug::Off || rt.reflection_view) && rt.mode == RayTracing::Mode::Off)
      WarnF("gfx: RT_DEBUG needs RT\n");
  }
  if (const char* e = Env("RT_SHADOW_LOG")) rt.shadow_log = *e && *e != '0';
  // <ID>_RT_GAME_SHADOWS=lit: the game's own shadow maps, where shaders
  // still read them, read as lit everywhere (RayShadow::own_map).
  if (const char* e = Env("RT_GAME_SHADOWS")) rt.own_maps_lit = std::strcmp(e, "lit") == 0;
  if (const char* e = Env("RT_LIGHT_MASKS"); e && *e) rt.local_light_masks = uint32_t(std::strtoul(e, nullptr, 10));
  if (const char* e = Env("RT_DENOISE")) rt.denoise = *e == '1';
  rt.denoise = rt.denoise && Game().ray_denoise_consumer;
  // (The game's config gives the mode by default; the variable overrides it.)
  if (Game().ray_many_lights) rt.many_lights = *Game().ray_many_lights;
  if (const char* e = Env("RT_MANY_LIGHTS")) {
    rt.many_lights.mode = gfx::RayManyLights::Mode::Off;
    if (!std::strcmp(e, "add"))
      rt.many_lights.mode = gfx::RayManyLights::Mode::Add;
    else if (!std::strcmp(e, "only"))
      rt.many_lights.mode = gfx::RayManyLights::Mode::Only;
    else if (std::strcmp(e, "off"))
      WarnF("gfx: RT_MANY_LIGHTS=%s: not off, add or only, so off\n", e);
  }
  if (!Game().ray_light_volume_consumer || !Game().ray_many_lights) rt.many_lights.mode = gfx::RayManyLights::Mode::Off;
  // <ID>_RT_OCCLUSION=0: no ray-traced ambient occlusion (on where the game
  // names its shaders and the rays' length).
  rt.occlusion_radius = Game().ray_occlusion_consumer ? Game().ray_occlusion_radius : 0.0f;
  if (const char* e = Env("RT_OCCLUSION"); e && *e == '0') rt.occlusion_radius = 0.0f;
  rt.bounce_distance = Game().ray_occlusion_consumer ? Game().ray_bounce_distance : 0.0f;
  if (rt.mode != RayTracing::Mode::Off) d->SetRayTracing(rt);
  // <ID>_NO_BC=1: DXT decoded on upload, as on a GPU without BC sampling.
  if (const char* e = Env("NO_BC"); e && *e == '1') d->DecodeDxtOnUpload();
  return d;
}

}  // namespace recomp::hle
