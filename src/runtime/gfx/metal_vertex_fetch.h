// RECOMP_VERTEX_FETCH: a vertex shader's inputs read by Metal's vertex fetch
// (a vertex descriptor and stage_in, MetalStageInPrelude) instead of pulled
// from a buffer a word at a time by the prelude's r_fetch. Only where the
// descriptor gives exactly what r_fetch would: every input of a type with a
// Metal format of the same values, at 4-aligned offsets and strides.
#pragma once

#import <Metal/Metal.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace recomp::gfx {

// Stream s of a draw at vertex buffer kVfStreamBuffer + s (above the
// prelude's buffers 0-5).
constexpr int kVfStreamBuffer = 8;
constexpr int kVfStreams = 16;

// The Metal format with r_fetch's values for D3DDECLTYPE `t` (its bytes in
// `*bytes`), MTLVertexFormatInvalid for one without: UDEC3 (13) has no
// unnormalized 10:10:10 format, DEC3N's (14) w is its 2-bit field in Metal,
// 1 in r_fetch. Checked against r_fetch by tests/vertex_fetch_parity.mm.
inline MTLVertexFormat VfFormat(uint32_t t, uint32_t* bytes) {
  switch (t) {
    case 0: *bytes = 4; return MTLVertexFormatFloat;
    case 1: *bytes = 8; return MTLVertexFormatFloat2;
    case 2: *bytes = 12; return MTLVertexFormatFloat3;
    case 3: *bytes = 16; return MTLVertexFormatFloat4;
    case 4: *bytes = 4; return MTLVertexFormatUChar4Normalized_BGRA;  // D3DCOLOR
    case 5: *bytes = 4; return MTLVertexFormatUChar4;
    case 6: *bytes = 4; return MTLVertexFormatShort2;
    case 7: *bytes = 8; return MTLVertexFormatShort4;
    case 8: *bytes = 4; return MTLVertexFormatUChar4Normalized;
    case 9: *bytes = 4; return MTLVertexFormatShort2Normalized;
    case 10: *bytes = 8; return MTLVertexFormatShort4Normalized;
    case 11: *bytes = 4; return MTLVertexFormatUShort2Normalized;
    case 12: *bytes = 8; return MTLVertexFormatUShort4Normalized;
    case 15: *bytes = 4; return MTLVertexFormatHalf2;
    case 16: *bytes = 8; return MTLVertexFormatHalf4;
    default: *bytes = 0; return MTLVertexFormatInvalid;
  }
}

// Input i of a draw (attribute i): its D3DDECLTYPE, stream, byte offset in
// the stream's vertex, the stream's stride and its step (VertexStream::step).
struct VfInput {
  uint32_t type, stream, offset, stride, step = 0;
};

// Why VfLayoutOf refused a layout (its first input that cannot be given).
enum class VfWhy : uint8_t {
  None,
  Udec3,       // D3DDECLTYPE_UDEC3: no Metal format
  Dec3n,       // D3DDECLTYPE_DEC3N: Metal's w differs
  Type,        // another type without a format (17+)
  Stride0,     // one element for every vertex
  Unaligned,   // offset or stride not a multiple of 4
  PastStride,  // the element runs past its stride
  TwoStrides,  // one stream given two strides
  Stream,      // a stream past kVfStreams
  Count
};

inline const char* VfWhyName(VfWhy w) {
  switch (w) {
    case VfWhy::Udec3: return "UDEC3";
    case VfWhy::Dec3n: return "DEC3N";
    case VfWhy::Type: return "other type";
    case VfWhy::Stride0: return "stride 0";
    case VfWhy::Unaligned: return "unaligned";
    case VfWhy::PastStride: return "past its stride";
    case VfWhy::TwoStrides: return "two strides";
    case VfWhy::Stream: return "stream";
    default: return "-";
  }
}

// A draw's layout: its hash (the inputs as given) and the streams it reads.
struct VfLayout {
  uint64_t hash = 0;
  uint32_t streams = 0;  // bit s: stream s
};

// Whether a vertex descriptor can give what r_fetch reads for inputs
// 0..n-1, and their layout: not for a type without a format (VfFormat), an
// offset or stride not a multiple of 4, a stride of 0 (one element for
// every vertex: left to r_fetch), an element past its stride, a stream past
// kVfStreams, a stream given two strides.
inline bool VfLayoutOf(const VfInput* in, size_t n, VfLayout* out, VfWhy* why = nullptr) {
  auto no = [why](VfWhy w) {
    if (why) *why = w;
    return false;
  };
  uint64_t h = 0xCBF29CE484222325ull;
  auto mix = [&h](uint32_t v) {
    for (int b = 0; b < 4; b++) h = (h ^ ((v >> (8 * b)) & 0xFFu)) * 0x100000001B3ull;
  };
  mix(uint32_t(n));
  uint32_t streams = 0, stride_of[kVfStreams] = {};
  for (size_t i = 0; i < n; i++) {
    const VfInput& v = in[i];
    uint32_t bytes = 0;
    if (VfFormat(v.type, &bytes) == MTLVertexFormatInvalid)
      return no(v.type == 13 ? VfWhy::Udec3 : v.type == 14 ? VfWhy::Dec3n : VfWhy::Type);
    if (v.stream >= uint32_t(kVfStreams)) return no(VfWhy::Stream);
    // Stride 0: one element for every vertex, Metal's constant step
    // function (VfDescribe) reads it as r_fetch does.
    if ((v.stride & 3) || (v.offset & 3)) return no(VfWhy::Unaligned);
    if (v.stride && v.offset + bytes > v.stride) return no(VfWhy::PastStride);
    if ((streams >> v.stream) & 1) {
      if (stride_of[v.stream] != v.stride) return no(VfWhy::TwoStrides);
    } else {
      streams |= 1u << v.stream;
      stride_of[v.stream] = v.stride;
    }
    mix(v.type);
    mix(v.stream);
    mix(v.offset);
    mix(v.stride);
    if (v.step) mix(~v.step);  // (the others keep their hashes)
  }
  out->hash = h;
  out->streams = streams;
  if (why) *why = VfWhy::None;
  return true;
}

// The vertex descriptor of inputs 0..n-1 (input i: attribute i, stream s:
// buffer kVfStreamBuffer + s), nil where VfLayoutOf says none.
inline MTLVertexDescriptor* VfDescribe(const VfInput* in, size_t n, VfLayout* out) {
  if (!VfLayoutOf(in, n, out)) return nil;
  const uint32_t streams = out->streams;
  MTLVertexDescriptor* d = [MTLVertexDescriptor vertexDescriptor];
  for (size_t i = 0; i < n; i++) {
    uint32_t bytes = 0;
    MTLVertexAttributeDescriptor* a = d.attributes[i];
    a.format = VfFormat(in[i].type, &bytes);
    a.offset = in[i].offset;
    a.bufferIndex = NSUInteger(kVfStreamBuffer) + in[i].stream;
  }
  for (int s = 0; s < kVfStreams; s++) {
    if (!((streams >> s) & 1)) continue;
    MTLVertexBufferLayoutDescriptor* l = d.layouts[NSUInteger(kVfStreamBuffer + s)];
    uint32_t stride = 0, step = 0, end = 0;
    for (size_t i = 0; i < n; i++)
      if (in[i].stream == uint32_t(s)) {
        uint32_t bytes = 0;
        VfFormat(in[i].type, &bytes);
        stride = in[i].stride;
        step = in[i].step;
        end = std::max(end, in[i].offset + bytes);
      }
    // Stride 0: the same element for every vertex (and every instance),
    // Metal's constant step; its stride unused but required (the elements'
    // end, a multiple of 4).
    l.stepFunction = !stride ? MTLVertexStepFunctionConstant
                     : step  ? MTLVertexStepFunctionPerInstance
                             : MTLVertexStepFunctionPerVertex;
    l.stepRate = !stride ? 0 : std::max(step, 1u);
    l.stride = stride ? stride : (end + 3) & ~3u;
  }
  return d;
}

}  // namespace recomp::gfx
