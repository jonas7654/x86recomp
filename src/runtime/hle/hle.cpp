#include "runtime/hle/hle.h"
#include "runtime/platform.h"

#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <set>
#include <deque>
#include <string>
#include <typeinfo>
#include <vector>

#include "runtime/hle/com.h"
#include "runtime/hle/win32.h"
#include "runtime/log.h"
#include "runtime/watchdog.h"
#if defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_TV
#include "tvos_watchdog_refs.h"
#endif
#endif

namespace recomp::hle {

thread_local int t_hle_depth = 0;

namespace {

std::map<std::pair<std::string, std::string>, Def>& Registry() {
  static std::map<std::pair<std::string, std::string>, Def> r;
  return r;
}

// Real export tables of provided DLLs whose games fetch every entry point
// up front (see Exports in hle.h).
std::map<std::string, std::set<std::string>>& DeclaredExports() {
  static std::map<std::string, std::set<std::string>> e;
  return e;
}

struct Slot {
  std::string dll, name;
  const Def* def;  // nullptr: unimplemented
  // DirectDraw/Direct3D 7 entry points run under one process-wide lock,
  // like DirectDraw with DDSCL_MULTITHREADED (which the game requests):
  // its worker thread uploads textures while the main thread renders,
  // and neither our ddraw state nor the d3d9 device is reentrant.
  bool graphics;
  // For the short way through CallThunk: whether it may be taken, name,
  // and the bytes a stdcall handler's call pops.
  bool plain;
  const char* text;
  uint32_t pops;
};

std::mutex g_slots_mu;  // serialises AddSlot
std::deque<Slot> g_slots;  // under g_slots_mu; stable refs
std::recursive_mutex g_graphics_mu;
std::once_flag g_hle_env_once;
const char* g_trace_filter = nullptr;
double g_slow_ms = 0.0;
bool g_slow_on = false;

void InitHleEnv() {
  std::call_once(g_hle_env_once, [] {
    g_trace_filter = Env("TRACE_FILTER");
    const char* e = Env("HLE_SLOW");
    g_slow_ms = e ? std::atof(e) : 0.0;
    g_slow_on = g_slow_ms > 0.0;
  });
}

// CallThunk's view of g_slots, read without a lock (it runs on every
// import call): index = (thunk - kThunkBase) / kThunkStride. AddSlot
// stores each pointer with release once its Slot is complete.
constexpr size_t kMaxSlots = kDataExportOffset / kThunkStride;
std::atomic<const Slot*> g_slot_table[kMaxSlots];

// Pseudo HMODULEs for DLLs we provide. Real modules are guest pointers to
// a PE header; nothing in the game dereferences these, so a recognisable
// value outside the arena's used ranges is enough.
const std::vector<std::string>& KnownDlls() {
  static const std::vector<std::string> dlls = {
      "kernel32.dll", "user32.dll",  "gdi32.dll",    "advapi32.dll",
      "ole32.dll",    "version.dll", "winmm.dll",    "wsock32.dll",
      "ddraw.dll",    "mss32.dll",   "binkw32.dll",  "dbghelp.dll",
      "imm32.dll",    "shfolder.dll", "ntdll.dll",   "opengl32.dll",
      "d3d9.dll",     "xinput1_3.dll"};
  return dlls;
}

// The thunk region of this process's mode.
gaddr ThunkBase() { return g_proc->x64 ? kThunkBase64 : kThunkBase; }
gaddr ModuleRegion() { return g_proc->x64 ? kModuleRegion64 : kModuleRegion; }

gaddr AddSlot(const std::string& dll, const std::string& name) {
  InitHleEnv();
  std::lock_guard<std::mutex> l(g_slots_mu);
  for (size_t i = 0; i < g_slots.size(); i++)
    if (g_slots[i].dll == dll && g_slots[i].name == name)
      return ThunkBase() + uint32_t(i) * kThunkStride;
  if (g_slots.size() >= kMaxSlots) FatalF("thunk region exhausted");
  gaddr thunk = ThunkBase() + uint32_t(g_slots.size()) * kThunkStride;
  auto it = Registry().find({dll, name});
  const Def* def = it == Registry().end() ? nullptr : &it->second;
  g_slots.push_back({dll, name, def, dll == "ddraw.dll", def && dll != "ddraw.dll" && !g_proc->x64,
                     nullptr, 4 + (def && def->nargs > 0 ? 4 * uint32_t(def->nargs) : 0)});
  g_slots.back().text = g_slots.back().name.c_str();
  g_slot_table[g_slots.size() - 1].store(&g_slots.back(),
                                         std::memory_order_release);
  return thunk;
}

struct DataDef {
  uint32_t size;
  void (*init)(gaddr);
};
std::map<std::pair<std::string, std::string>, DataDef>& DataRegistry() {
  static std::map<std::pair<std::string, std::string>, DataDef> r;
  return r;
}

// The guest address of a data export (allocated and initialised on first
// use), or 0 if dll!name is not one.
gaddr DataAddress(const std::string& dll, const std::string& name) {
  static std::mutex mu;
  static std::map<std::pair<std::string, std::string>, gaddr> placed;
  static gaddr next = 0;
  auto it = DataRegistry().find({dll, name});
  if (it == DataRegistry().end()) return 0;
  std::lock_guard<std::mutex> l(mu);
  gaddr& a = placed[{dll, name}];
  if (a) return a;
  if (!next) next = ThunkBase() + kDataExportOffset;
  a = next;
  next = (next + it->second.size + 15) & ~15ull;
  if (next > ThunkBase() + kThunkRegionSize - 0x1000) FatalF("data export region exhausted");
  if (it->second.init) it->second.init(a);
  return a;
}

}  // namespace

Registrar::Registrar(const char* dll, const char* name, int nargs, Fn fn, bool x64) {
  Registry()[{dll, name}] = Def{nargs, fn, x64};
}

DataExport::DataExport(const char* dll, const char* name, uint32_t size, void (*init)(gaddr)) {
  DataRegistry()[{dll, name}] = DataDef{size, init};
}

Exports::Exports(const char* dll, std::initializer_list<const char*> names) {
  auto& s = DeclaredExports()[dll];
  for (const char* n : names) s.insert(n);
}

std::string NormaliseDll(std::string dll) {
  dll = win32::Lower(dll);
  size_t slash = dll.find_last_of("\\/");
  if (slash != std::string::npos) dll = dll.substr(slash + 1);
  if (dll.find('.') == std::string::npos) dll += ".dll";
  // The UCRT's API sets (api-ms-win-crt-runtime-l1-1-0.dll, ...) are all
  // ucrtbase.dll, as Windows' API set map resolves them.
  if (dll.rfind("api-ms-win-crt-", 0) == 0) return "ucrtbase.dll";
  return dll;
}

gaddr ImportThunk(const std::string& dll, const std::string& name) {
  std::string n = NormaliseDll(dll);
  if (gaddr data = DataAddress(n, name)) return data;
  if (!Registry().count({n, name}))
    RECOMP_TRACE("hle: import %s!%s has no handler\n", n.c_str(), name.c_str());
  return AddSlot(n, name);
}

std::atomic<bool> g_lean_thunks{false};

void PrepareThunks() {
  const char* e = std::getenv("RECOMP_LEAN_THUNKS");
  if (!e || std::strcmp(e, "1") || Env("HLE_SLOW") || g_proc->x64) return;
  WarnF("hle: import calls by the short way (RECOMP_LEAN_THUNKS)\n");
  g_lean_thunks.store(true, std::memory_order_relaxed);
}

void CallThunk(Ctx& c, gaddr thunk) {
  // The same as below for a 32-bit guest's call with nothing to trace,
  // time or lock.
  if (g_lean_thunks.load(std::memory_order_relaxed) && !g_trace) {
    const gaddr at = thunk - kThunkBase;
    const Slot* s = at < kDataExportOffset && at % kThunkStride == 0
                        ? g_slot_table[at / kThunkStride].load(std::memory_order_acquire)
                        : nullptr;
    if (s && s->plain) {
      struct Inside {
        InsideImport& now;
        const InsideImport saved;
        Inside(InsideImport& t, const char* name, uint32_t ret) : now(t), saved(t) {
          t = {name, ret, saved.depth + 1};
        }
        ~Inside() { now = saved; }
      };
      uint32_t r;
      {
        const Inside inside(t_inside, s->text, Rd32(c.esp));
        r = uint32_t(s->def->fn(c));
      }
      c.eax = r;
      c.esp += s->pops;
      return;
    }
  }
  const bool x64 = g_proc->x64;
  const gaddr off = thunk - ThunkBase();
  size_t idx = off / kThunkStride;
  const Slot* s = nullptr;
  if (off % kThunkStride == 0 && idx < kMaxSlots)
    s = g_slot_table[idx].load(std::memory_order_acquire);
  const unsigned long long ret = x64 ? Rd64(c.rsp) : Rd32(c.esp);
  if (!s)
    FatalF("call to unknown thunk %08llX (return address %08llX)",
           (unsigned long long)thunk, ret);
  if (!s->def) {
    // A COM method ("Iface::Method"): which object the call was made on.
    std::string self;
    if (!x64 && s->name.find("::") != std::string::npos) {
      uint32_t p = Rd32(c.esp + 4);
      std::shared_ptr<com::Object> o = com::Lookup(p);
      char buf[160];
      if (o)
        std::snprintf(buf, sizeof buf, "; this %08X: a live %s, refs %u, vtable %08X", p,
                      typeid(*o).name(), o->refs.load(), Rd32(p));
      else
        std::snprintf(buf, sizeof buf, "; this %08X: no live HLE object (vtable %08X)", p,
                      g_proc->mem.IsCommitted(p) ? Rd32(p) : 0u);
      self = buf;
    }
    FatalF("unimplemented import %s!%s called (return address %08llX)%s",
           s->dll.c_str(), s->name.c_str(), ret, self.c_str());
  }
  if (x64 && !s->def->x64)
    FatalF("import %s!%s called from x64 code: its handler is not audited for "
           "x64 guests (HLE64) (return address %08llX)",
           s->dll.c_str(), s->name.c_str(), ret);
  const Def& d = *s->def;
  // For hang dumps: which import this thread is inside (innermost). A
  // guest exception's unwind (GuestResume) may leave through the handler,
  // so this is undone on the way out either way.
  struct Inside {
    const char* saved_name = t_wd_hle_name;
    uint64_t saved_ret = t_wd_hle_ret;
    Inside(const char* name, uint64_t ret) {
      t_wd_hle_name = name;
      t_wd_hle_ret = ret;
      ++t_hle_depth;
    }
    ~Inside() {
      --t_hle_depth;
      t_wd_hle_name = saved_name;
      t_wd_hle_ret = saved_ret;
    }
  };
  uint64_t r;
#if defined(TARGET_OS_TV) && TARGET_OS_TV
  static const bool refs = [] {
    const char* e = std::getenv("GTAIV_WATCHDOG_REFS");
    if (!e || *e != '1' || e[1]) return false;
    WarnF("a15: watchdog refs enabled\n");
    return true;
  }();
#else
  constexpr bool refs = false;
#endif
  if (!g_trace && !g_slow_on && !s->graphics && !refs) [[likely]] {
    Inside inside(s->name.c_str(), ret);
    r = d.fn(c);
  } else {
    // <ID>_TRACE_FILTER=mss32 (substring of "dll!name") narrows the trace.
    const bool trace = g_trace && (!g_trace_filter || (s->dll + "!" + s->name).find(g_trace_filter) !=
                                                          std::string::npos);
    if (trace) {
      std::string args;
      for (int i = 0; i < std::max(d.nargs, 0) && i < 8; i++) {
        char buf[24];
        std::snprintf(buf, sizeof buf, i ? ", %llX" : "%llX", (unsigned long long)Arg(c, i));
        args += buf;
      }
      TraceF("[%04X] %s!%s(%s) from %08llX\n", CurrentThread()->tid,
             s->dll.c_str(), s->name.c_str(), args.c_str(), ret);
    }
    // <ID>_HLE_SLOW=ms: calls that took longer are logged, with the time
    // spent waiting for the graphics lock.
    uint64_t t0 = g_slow_on ? platform::MonotonicNs() : 0, t_locked = t0;
    auto invoke = [&] {
      std::unique_lock<std::recursive_mutex> gl;
      if (s->graphics) gl = std::unique_lock<std::recursive_mutex>(g_graphics_mu);
      if (t0) t_locked = platform::MonotonicNs();
      r = d.fn(c);
    };
#if defined(TARGET_OS_TV) && TARGET_OS_TV
    if (refs) {
      WatchdogRefs inside(t_wd_hle_name, t_wd_hle_ret, t_hle_depth, s->name.c_str(), ret);
      invoke();
    } else
#endif
    {
      Inside inside(s->name.c_str(), ret);
      invoke();
    }
    if (t0) {
      const uint64_t t1 = platform::MonotonicNs();
      if (double(t1 - t0) / 1e6 > g_slow_ms)
        std::fprintf(stderr, "slow: thread %04X %s %.1f ms (graphics lock wait %.1f ms) from %08llX\n",
                     CurrentThread()->tid, s->name.c_str(), double(t1 - t0) / 1e6,
                     double(t_locked - t0) / 1e6, ret);
    }
    if (trace) TraceF("[%04X]   -> %llX\n", CurrentThread()->tid, (unsigned long long)r);
  }
  if (x64) {
    c.rax = r;
    c.rsp += 8;  // the caller pops its own arguments
  } else {
    c.eax = uint32_t(r);
    c.esp += 4 + (d.nargs > 0 ? 4 * uint32_t(d.nargs) : 0);
  }
}

gaddr ModuleHandle(const std::string& dll) {
  std::string n = NormaliseDll(dll);
  const auto& k = KnownDlls();
  auto it = std::find(k.begin(), k.end(), n);
  if (it == k.end()) return 0;
  return ModuleRegion() + uint32_t(it - k.begin()) * 0x10000;
}

gaddr ProcAddress(gaddr hmodule, const std::string& name) {
  const auto& k = KnownDlls();
  gaddr idx = (hmodule - ModuleRegion()) / 0x10000;
  if (hmodule < ModuleRegion() || idx >= k.size()) return 0;
  if (gaddr data = DataAddress(k[idx], name)) return data;
  const std::string& dll = k[idx];
  if (!Registry().count({dll, name})) {
    auto ex = DeclaredExports().find(dll);
    if (ex != DeclaredExports().end() && ex->second.count(name))
      return AddSlot(dll, name);  // a real export; fatal if ever called
    WarnF("GetProcAddress(%s, %s): not implemented, returning NULL\n",
          dll.c_str(), name.c_str());
    return 0;
  }
  return AddSlot(dll, name);
}

gaddr ThunkFor(const std::string& dll, const std::string& name) {
  return AddSlot(dll, name);
}

// TEB LastErrorValue: +0x34 (32-bit), +0x68 (x64).
void SetLastError(uint32_t e) {
  Wr32(CurrentThread()->teb + (g_proc->x64 ? 0x68 : 0x34), e);
}

uint32_t CopyOut(gaddr buf, uint32_t size, const std::string& s) {
  if (s.size() + 1 > size) return uint32_t(s.size() + 1);
  PutStr(buf, s);
  return uint32_t(s.size());
}

uint32_t PutCounted(gaddr buf, uint32_t cap, const std::string& s, bool wide) {
  if (!cap) return uint32_t(s.size() + 1);
  if (s.size() + 1 > cap) {
    SetLastError(win32::kErrorInsufficientBuffer);
    return 0;
  }
  if (wide)
    PutWStr(buf, s);
  else
    PutStr(buf, s);
  return uint32_t(s.size() + 1);
}

}  // namespace recomp::hle
