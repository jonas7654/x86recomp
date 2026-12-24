#pragma once
// RECOMP_SPATIAL_FAST=1, with the MetalFX spatial upscaler: the upscale and
// the sharpening in one render pass instead of MetalFX's spatial scaler
// and a separate RCAS pass. Catmull-Rom through five bilinear taps, then a
// cross of four more taps for a contrast-limited sharpen (RCAS-like: the
// negative lobe shrinks where the neighbourhood nears black or white).
// Meant for mild ratios (900p to 1080p, 1.2x), where an edge-directed
// scaler gains little. A render pass, so the output needs no shader-write
// usage. Header-only (Objective-C++, Metal).

#import <Metal/Metal.h>

#include "runtime/gfx/gpu_timer.h"

namespace recomp::gfx {

inline constexpr const char* kSpatialFastMsl = R"(
#include <metal_stdlib>
using namespace metal;
constexpr sampler lin(filter::linear, address::clamp_to_edge);
struct V { float4 pos [[position]]; float2 uv; };
vertex V spatial_fast_vs(uint id [[vertex_id]]) {
  const float2 p = float2((id << 1) & 2, id & 2);
  return V{float4(p * float2(2, -2) + float2(-1, 1), 0, 1), p};
}
static float4 cr5(texture2d<float> src, float2 uv) {
  const float2 size = float2(src.get_width(), src.get_height());
  const float2 pos = uv * size, c = floor(pos - 0.5) + 0.5, f = pos - c;
  const float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  const float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
  const float2 w12 = w1 + w2, t12 = (c + w2 / w12) / size, t0 = (c - 1.0) / size, t3 = (c + 2.0) / size;
  const float a = w12.x * w0.y, b = w0.x * w12.y, m = w12.x * w12.y, d = w3.x * w12.y, e = w12.x * w3.y;
  const float4 r = src.sample(lin, float2(t12.x, t0.y)) * a + src.sample(lin, float2(t0.x, t12.y)) * b +
                   src.sample(lin, t12) * m + src.sample(lin, float2(t3.x, t12.y)) * d +
                   src.sample(lin, float2(t12.x, t3.y)) * e;
  return max(r / (a + b + m + d + e), 0.0);
}
// k.xy: one output pixel in uv; k.z: sharpening 0..1.
fragment float4 spatial_fast_fs(V in [[stage_in]], texture2d<float> src [[texture(0)]],
                                constant float4& k [[buffer(0)]]) {
  const float4 c = cr5(src, in.uv);
  if (k.z <= 0.0) return c;
  const float2 inv = k.xy;
  const float4 n = src.sample(lin, in.uv - float2(0, inv.y)), s = src.sample(lin, in.uv + float2(0, inv.y));
  const float4 w = src.sample(lin, in.uv - float2(inv.x, 0)), e = src.sample(lin, in.uv + float2(inv.x, 0));
  const float4 mn = min(min(min(n, s), min(w, e)), c), mx = max(max(max(n, s), max(w, e)), c);
  const float4 lob = clamp(min(mn, 1.0 - mx) / max(mx, 1e-3), 0.0, 1.0) * (-0.25 * k.z);
  return clamp((c + lob * (n + s + w + e)) / (1.0 + 4.0 * lob), 0.0, 1.0);
}
// The same for less (RECOMP_DYNAMIC_SCALE), five reads instead of nine, in 16-bit float. Along one axis Catmull-Rom is
// (1 + g) S(0) - g / 2 (S(-1) + S(1)) with g = f (1 - f), S bilinear reads one texel apart; so the cross that sharpens
// also makes the upscale (its corners left out, as above).
fragment half4 spatial_light_fs(V in [[stage_in]], texture2d<half> src [[texture(0)]], constant float4& k [[buffer(0)]]) {
  const float2 size = float2(src.get_width(), src.get_height()), uv = in.uv, d = 1.0 / size;
  const half2 f = half2(fract(uv * size - 0.5)), g = f * (1.0h - f);
  const half3 c = src.sample(lin, uv).rgb;
  const half3 n = src.sample(lin, uv - float2(0, d.y)).rgb, s = src.sample(lin, uv + float2(0, d.y)).rgb;
  const half3 w = src.sample(lin, uv - float2(d.x, 0)).rgb, e = src.sample(lin, uv + float2(d.x, 0)).rgb;
  const half3 x = max(c * (1.0h + g.x + g.y) - 0.5h * (g.x * (w + e) + g.y * (n + s)), 0.0h);
  const half3 mn = min(min(min(n, s), min(w, e)), x), mx = max(max(max(n, s), max(w, e)), x);
  const half3 lob = clamp(min(mn, 1.0h - mx) / max(mx, 1e-3h), 0.0h, 1.0h) * half(-0.25 * k.z);
  return half4(clamp((x + lob * (n + s + w + e)) / (1.0h + 4.0h * lob), 0.0h, 1.0h), 1.0h);
}
)";

struct SpatialFast {
  id<MTLLibrary> lib = nil;
  id<MTLRenderPipelineState> pipe = nil, light_pipe = nil;
  MTLPixelFormat format = MTLPixelFormatInvalid;

  // Compiles the shaders; false (and the switch stays without effect) if
  // they do not build.
  bool SetUp(id<MTLDevice> dev, NSString** error) {
    NSError* err = nil;
    lib = [dev newLibraryWithSource:@(kSpatialFastMsl) options:nil error:&err];
    if (!lib && error) *error = err.localizedDescription;
    return lib != nil;
  }

  // `in` (the scene after SMAA) upscaled into all of `out`, sharpened by
  // `sharpness` (0..1, 0: none), as one timed render pass. `light`: by
  // spatial_light_fs.
  void Encode(id<MTLCommandBuffer> cmd, id<MTLTexture> in, id<MTLTexture> out, float sharpness, bool light = false) {
    if (!lib) return;
    if (format != out.pixelFormat) pipe = light_pipe = nil;
    id<MTLRenderPipelineState> __strong& p = light ? light_pipe : pipe;
    if (!p) {
      MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
      d.vertexFunction = [lib newFunctionWithName:@"spatial_fast_vs"];
      d.fragmentFunction = [lib newFunctionWithName:light ? @"spatial_light_fs" : @"spatial_fast_fs"];
      d.colorAttachments[0].pixelFormat = out.pixelFormat;
      p = [lib.device newRenderPipelineStateWithDescriptor:d error:nil];
      format = out.pixelFormat;
      if (!p) return;
    }
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = out;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> e = TimedRender(cmd, rp, light ? "spatial light" : "spatial fast");
    [e setRenderPipelineState:p];
    [e setFragmentTexture:in atIndex:0];
    const float k[4] = {1.0f / float(out.width), 1.0f / float(out.height), sharpness, 0};
    [e setFragmentBytes:k length:sizeof k atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
  }
};

}  // namespace recomp::gfx
