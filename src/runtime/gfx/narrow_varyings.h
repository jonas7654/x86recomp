#pragma once
// RECOMP_NARROW_VARYINGS: a vertex shader hands a pixel shader only the components that one reads.
//
// D3D9 shaders pass registers of four components, and their translations declare them so. Metal's compiler leaves
// out an output no fragment input names, but no single component of one: where a pixel shader reads two of a float4,
// the vertex work, the vertices kept for the tiles and each triangle's setup still pay for four. A ps_3_0 shader
// declares what it reads (dcl_texcoord v0.xy: hlsl::Program::varying_reads), so a pair of variants can pass just that,
// packed to the front. Each component is interpolated on its own: what the pixel shader reads keeps its bits.
#include <cstdint>
#include <string>
#include <vector>

#include "runtime/hlsl/hlsl.h"

namespace recomp::gfx {

// A varying of which some components, not all, are read: its location and the mask of those (bit 0: x).
struct VaryingRead {
  int location = 0;
  uint32_t mask = 0xF;
};

// Those of pixel shader `ps` (empty: nothing to cut, or not known).
inline std::vector<VaryingRead> NarrowReads(const hlsl::Program& ps) {
  std::vector<VaryingRead> out;
  for (const hlsl::Semantic& s : ps.varyings) {
    const int l = hlsl::VaryingLocation(s);
    if (l < 0 || size_t(l) >= ps.varying_reads.size()) continue;
    const uint32_t m = ps.varying_reads[size_t(l)];
    if (m && m != 0xF) out.push_back({l, m});
  }
  return out;
}

// Tells the sets of reads apart, whatever their order; 0 for none. For the vertex shader's variants.
inline uint64_t NarrowKey(const std::vector<VaryingRead>& reads) {
  uint64_t masks[2] = {};
  for (const VaryingRead& r : reads) masks[r.location >> 4 & 1] |= uint64_t(r.mask) << ((r.location & 15) * 4);
  if (reads.empty()) return 0;
  const uint64_t h = (masks[0] * 0x9E3779B97F4A7C15ull) ^ (masks[1] + 0x632BE59BD9B4E019ull) * 0xC2B2AE3D27D4EB4Full;
  return h ? h : 1;
}

namespace narrow {

inline std::string Type(uint32_t mask) {
  const int n = __builtin_popcount(mask);
  return n == 1 ? "float" : "vec" + std::to_string(n);
}
inline std::string Swizzle(uint32_t mask) {
  std::string s = ".";
  for (int i = 0; i < 4; i++)
    if (mask >> i & 1) s += "xyzw"[i];
  return s;
}
// The declaration both translators give location `l`: "layout(location = L) [centroid ]in|out vec4 NAME;" on a line
// of its own. False if there is none.
struct Decl {
  size_t at = 0, size = 0;
  std::string head, name;  // the text up to the type, the variable
};
inline bool Find(const std::string& glsl, int l, const char* way, Decl* d) {
  const std::string start = "layout(location = " + std::to_string(l) + ") ", type = std::string(" ") + way + " vec4 ";
  for (size_t at = 0; at < glsl.size();) {
    size_t end = glsl.find('\n', at);
    if (end == std::string::npos) end = glsl.size();
    const size_t t = glsl.compare(at, start.size(), start) ? std::string::npos : glsl.find(type, at + start.size() - 1);
    if (t != std::string::npos && t < end && glsl[end - 1] == ';') {
      d->at = at;
      d->size = end - at;
      d->head = glsl.substr(at, t - at) + " " + way + " ";
      d->name = glsl.substr(t + type.size(), end - 1 - t - type.size());
      return true;
    }
    at = end + 1;
  }
  return false;
}

}  // namespace narrow

// The pixel shader's translation with its inputs `reads` that narrow (what it does not read of them is 0). Empty if
// one is not declared as expected.
inline std::string NarrowInputs(std::string glsl, const std::vector<VaryingRead>& reads) {
  for (const VaryingRead& r : reads) {
    narrow::Decl d;
    if (!narrow::Find(glsl, r.location, "in", &d)) return {};
    const std::string cut = "r_nv" + std::to_string(r.location);
    std::string full = "vec4(";
    const bool one = !(r.mask & (r.mask - 1));
    for (int i = 0, k = 0; i < 4; i++) {
      if (i) full += ", ";
      full += !(r.mask >> i & 1) ? "0.0" : one ? cut : cut + "." + "xyzw"[k++];
    }
    glsl.replace(d.at, d.size, d.head + narrow::Type(r.mask) + " " + cut + ";\n#define " + d.name + " " + full + ")");
  }
  return glsl;
}

// The vertex shader's translation for that pixel shader: main as it was, then its outputs passed on that narrow (one
// it does not write is not the pair's: left out). Empty if the text is not as expected.
inline std::string NarrowOutputs(std::string glsl, const std::vector<VaryingRead>& reads) {
  static const std::string kMain = "void main() {\n";
  const size_t m = glsl.find(kMain);
  if (m == std::string::npos || glsl.find(kMain, m + 1) != std::string::npos) return {};
  glsl.replace(m, kMain.size(), "void r_full_main() {\n");
  std::string out;
  for (const VaryingRead& r : reads) {
    narrow::Decl d;
    if (!narrow::Find(glsl, r.location, "out", &d)) continue;
    const std::string cut = "r_nv" + std::to_string(r.location);
    glsl.replace(d.at, d.size, d.head + narrow::Type(r.mask) + " " + cut + ";\nvec4 " + d.name + ";");
    out += "  " + cut + " = " + d.name + narrow::Swizzle(r.mask) + ";\n";
  }
  if (!glsl.empty() && glsl.back() != '\n') glsl += '\n';
  return glsl + "void main() {\n  r_full_main();\n" + out + "}\n";
}

}  // namespace recomp::gfx
