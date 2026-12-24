#pragma once
// RECOMP_TAA_UP=1, with TAA by render passes (RECOMP_TAA_RENDER): the scene's
// jittered frames gathered into a history of the finished picture's size,
// which may be larger than the scene (RECOMP_TAA_SCALED with
// RECOMP_RENDER_SCALE below 1, RECOMP_DYNAMIC_SCALE), and sharpened in the
// same pass. In place of taa_fs and of what follows it (RCAS, or the
// upscale of the scene's own size): every frame shows other points of the
// scene, so eight or sixteen of them hold more than one frame's pixels.
//
// A pixel of the picture takes the five samples of this frame around its
// place (a cross; where the jitter put them), weighted by their distance;
// their mean and deviation are the box its history is kept to, as taa_fs
// does (twice as wide where nothing moves). The motion is that of the
// nearest of the four depths around it (one gather). The history is read
// with the five bilinear taps of a Catmull-Rom filter; four of them lie in
// a ring around the pixel, and the sharpening is the difference to their
// mean, so it needs no reads of its own. The history itself is not
// sharpened. Twelve reads a pixel instead of taa_fs's nineteen and RCAS's
// five. What is finer than a frame's pixels (far wires, leaves) and does not
// fit into the box of a frame that missed it stays for that one frame; what a
// body has just left takes in the next few frames faster. The history's two
// bits of alpha tell both.
//
// The motion is the camera's: of a car or a person that moves by itself (also
// of the one the camera follows) the last picture shows something else at
// that place. So the history keeps the distance of what it shows, and where
// that is not the distance a thing of the still world would have had, it is
// left out: this frame's nine samples alone, weighted along the edge they
// show, give a smooth outline. Things whose own motion is known
// (body_motion.h) are followed instead: in the tiles of the picture where one
// may show, a second pipeline asks in whose box the point lies, and where it
// was a frame ago.
// Header-only (Objective-C++, Metal).

#import <Metal/Metal.h>

#include <cmath>
#include <cstring>

#include "runtime/gfx/body_motion.h"
#include "runtime/gfx/gpu_timer.h"

namespace recomp::gfx {

inline constexpr const char* kTaaUpMsl = R"(
#include <metal_stdlib>
using namespace metal;
struct U {
  float4x4 m;                        // this frame's clip space to the last one's (depth: in as stored, out unreversed)
  float2 in_size, in_per;            // the scene's size, and one over it
  float2 out_size, out_per;          // the picture's
  float2 ratio, jitter;              // the scene's over the picture's; the scene's shift, in its pixels
  float w_min, w_max, w_per_px;      // this frame's share, still and moving
  float gamma, still;                // half the box, in deviations: moving, and where nothing moves
  float k, root;                     // how fast a sample's weight falls with its distance; the root of it a pixel away
  float sure, surer;                 // how much the share follows the nearest sample's weight: sure + surer * weight
  float sharp, turn;                 // turn: of the rounding's noise
  uint reset, reversed;
};
// BodyMotion::Found. near: the picture (x and y from -1 to 1, the depth as stored) to metres around the camera; m: from
// there to the last picture; box: a point is in it where all three products are between -1 and 1 (the first of them).
struct Body { float4x4 m; float4 box[3]; };
// Those that may show in tile t of the picture's 64 by 36: list[start[t]] to list[start[t + 1] - 1].
struct Bodies { float4x4 near; ushort start[2306]; uchar list[12284]; int count, pad[3]; Body body[256]; };
constant bool with_bodies [[function_constant(0)]];
struct V { float4 pos [[position]]; };
vertex V taa_up_vs(uint id [[vertex_id]]) {
  return V{float4(float2((id << 1) & 2, id & 2) * float2(2, -2) + float2(-1, 1), 0, 1)};
}
// The tiles with a body (with_bodies), or those without one: two triangles each, the others' nowhere.
vertex V taa_up_tiles_vs(uint id [[vertex_id]], constant Bodies& o [[buffer(1)]]) {
  const uint n = id / 6, c = id % 6, x = n % 32, y = n / 32, t = 128 * y + 2 * x;  // (two by two of the lists' tiles)
  const bool any = o.start[t] != o.start[t + 2] || o.start[t + 64] != o.start[t + 66];
  if (any != with_bodies) return V{float4(-2, -2, 0, 1)};
  const float2 at = float2(x + (c == 1 || c > 3), y + (c == 2 || c == 3 || c == 5)) / float2(32, 18);
  return V{float4(at * float2(2, -2) + float2(-1, 1), 0, 1)};
}
constexpr sampler pt(filter::nearest, address::clamp_to_edge), li(filter::linear, address::clamp_to_edge);
static half3 yc(half3 c) {
  return half3(0.25h * (c.r + 2.0h * c.g + c.b), 0.5h * (c.r - c.b), 0.25h * (2.0h * c.g - c.r - c.b));
}
static half3 rgb(half3 c) { return half3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
// This frame alone, for where no history fits: its nine samples around the place, weighted by their distance, which
// counts less along the edge they show than across it.
static half3 alone(texture2d<half> color, float2 at, half2 d0, half3 c0, half3 c1, half3 c2, half3 c3, half3 c4) {
  const half3 c5 = yc(color.sample(pt, at, int2(-1, -1)).rgb), c6 = yc(color.sample(pt, at, int2(1, -1)).rgb),
              c7 = yc(color.sample(pt, at, int2(-1, 1)).rgb), c8 = yc(color.sample(pt, at, int2(1, 1)).rgb);
  const half2 rise = half2((c6.x + 2.0h * c2.x + c8.x) - (c5.x + 2.0h * c1.x + c7.x),
                           (c7.x + 2.0h * c4.x + c8.x) - (c5.x + 2.0h * c3.x + c6.x));
  const half steep = length(rise), sure = saturate(8.0h * steep);
  const half2 n = steep > 1.0e-3h ? rise / steep : half2(1.0h, 0.0h), k = mix(half2(1.5h), half2(2.0h, 0.3h), sure);
  const half3 c[9] = {c0, c1, c2, c3, c4, c5, c6, c7, c8};
  const half2 to[9] = {half2(0, 0),   half2(-1, 0), half2(1, 0),  half2(0, -1), half2(0, 1),
                       half2(-1, -1), half2(1, -1), half2(-1, 1), half2(1, 1)};
  half3 sum = 0.0h;
  half all = 0.0h;
  for (int i = 0; i < 9; i++) {
    const half2 v = d0 + to[i], a = half2(dot(v, n), v.x * n.y - v.y * n.x);
    const half w = exp(-dot(k, a * a));
    sum += c[i] * w, all += w;
  }
  return sum / all;
}
struct Out { float4 history [[color(0)]]; half4 picture [[color(1)]]; half distance [[color(2)]]; };
constant half3 kGrey = half3(0.0h, 0.5h, 0.5h);  // the history's two colour differences lie around a half
fragment Out taa_up_fs(V in [[stage_in]], texture2d<half> color [[texture(0)]], depth2d<float> depth [[texture(1)]],
                       texture2d<half> history [[texture(2)]], texture2d<half> distance [[texture(3)]],
                       constant U& u [[buffer(0)]],
                       constant Bodies& o [[buffer(1), function_constant(with_bodies)]]) {
  const float2 uv = in.pos.xy * u.out_per, place = in.pos.xy * u.ratio;
  // The scene's pixel whose sample is nearest: it lies at the centre less the jitter.
  const float2 mid = floor(place + u.jitter) + 0.5, at = mid * u.in_per, d0 = mid - u.jitter - place;
  const half3 c0 = yc(color.sample(pt, at).rgb), c1 = yc(color.sample(pt, at, int2(-1, 0)).rgb),
              c2 = yc(color.sample(pt, at, int2(1, 0)).rgb), c3 = yc(color.sample(pt, at, int2(0, -1)).rgb),
              c4 = yc(color.sample(pt, at, int2(0, 1)).rgb);
  // exp(-k d^2) of the five, all divided by the first's: their roots, squared.
  const half2 e = half2(u.k * d0), up2 = half(u.root) * exp(e), down2 = half(u.root) * exp(-e);
  const half2 up = up2 * up2, down = down2 * down2;
  half3 res = (c0 + c1 * up.x + c2 * down.x + c3 * up.y + c4 * down.y) / (1.0h + up.x + down.x + up.y + down.y);
  half ring = res.x;  // the brightness around it, for the sharpening
  // The history here from now on: 0 settled, 1/3 it did not fit in this frame, 2/3 young, 1 begun in this one.
  half state = u.reset ? 1.0h : 0.0h;
  const float chance = fract(dot(in.pos.xy, float2(0.7548777, 0.5698403)) + u.turn);  // even over pixels and frames
  // The nearest of the four texels around the corner this pixel is closest to.
  const float2 side = select(float2(-0.5), float2(0.5), d0 <= 0.0);
  const float4 deep = depth.gather(li, (mid + side) * u.in_per), z = u.reversed ? deep : 1.0 - deep;
  float now = max(max(z.x, z.y), max(z.z, z.w));  // one over the distance, up to a factor
  float2 off = side + (now == z.x ? float2(-0.5, 0.5) : now == z.y ? float2(0.5, 0.5)
                       : now == z.z ? float2(0.5, -0.5) : float2(-0.5, -0.5));
  if (with_bodies) {  // and of the four around the opposite corner: the points just beside a body's outline go along
    const float4 d = depth.gather(li, (mid - side) * u.in_per), y = u.reversed ? d : 1.0 - d;
    const float near = max(max(y.x, y.y), max(y.z, y.w));
    if (near > now) now = near, off = -side + (near == y.x ? float2(-0.5, 0.5) : near == y.y ? float2(0.5, 0.5)
                                               : near == y.z ? float2(0.5, -0.5) : float2(-0.5, -0.5));
  }
  bool own = false;  // whether it is of a thing that moves by itself
  if (u.reset == 0) {
    const float2 uq = clamp((mid + off) * u.in_per, 0.5 * u.in_per, 1.0 - 0.5 * u.in_per);
    const float4 here = float4(uq.x * 2.0 - 1.0, 1.0 - uq.y * 2.0, u.reversed ? now : 1.0 - now, 1.0);
    float4 p = u.m * here;
    if (with_bodies) {  // the first body whose box the point lies in: where that was a frame ago
      const float4 v = o.near * here, eye = float4(v.xyz / v.w, 1.0);
      const uint2 tile = min(uint2(uv * float2(64, 36)), uint2(63, 35));
      const uint t = 64 * tile.y + tile.x, end = o.start[t + 1];
      for (uint i = o.start[t]; i < end; i++) {
        constant Body& b = o.body[o.list[i]];
        const float3 in = abs(float3(dot(b.box[0], eye), dot(b.box[1], eye), dot(b.box[2], eye)));
        if (max(in.x, max(in.y, in.z)) < 1.0) {
          p = b.m * eye, own = true;
          break;
        }
      }
    }
    const float over = 1.0 / p.w;
    const float2 q = uv - uq + float2(0.5 + 0.5 * p.x * over, 0.5 - 0.5 * p.y * over), way = abs((q - uv) * u.in_size);
    const float moved = max(way.x, way.y) + 0.4 * min(way.x, way.y);  // (its length, to a twelfth)
    // One over the distance it should have, and the least one here.
    const float was = own ? p.z * over : 1.0 - p.z * over, far = 1.0 / max(was, 1.0e-5);
    const float least = min(min(z.x, z.y), min(z.z, z.w));
    // How little the history fits: from 0.4 % beside that distance (well) to 0.9 % (not at all).
    half lost = p.w > 0.0 && all(q >= 0.0) && all(q <= 1.0) ? 0.0h : 1.0h;
    // (Below zero: of a thing that moves by itself. Where nothing moves, only what such a thing leaves or takes is
    // asked about: a wire comes and goes by the scene's shift alone.)
    const half4 had = distance.gather(li, q), g = abs(had);
    const float low = min(min(g.x, g.y), min(g.z, g.w)), high = max(max(g.x, g.y), max(g.z, g.w));
    if (lost == 0.0h && (moved > 0.25 || own || any(had < 0.0h))) {
      // A road far away changes by more than that from line to line: its slope there and here (but not an
      // outline's step).
      const float fall = now - least;
      const float slope = 2.0 * (high - low) + (fall < 0.05 * now ? fall : 0.0);
      const float ahead = (was - high - slope) * far;
      lost = half(saturate((low - slope - was) * far * 200.0 - 0.8));
      if (ahead > 0.004) {
        // The other way round, all of it farther away: this thing is new at that place. A mast or a wire may only
        // have slipped between the last picture's samples; a body, which goes on four pixels in, moves by itself.
        const float4 same = step(0.95 * now, z);
        const float2 inward = sign(float2(same.y + same.z - same.x - same.w, same.x + same.y - same.z - same.w));
        const float there = depth.sample(pt, (mid + off + 4.0 * inward) * u.in_per);
        if (abs((u.reversed ? there : 1.0 - there) - now) < 0.05 * now) lost = half(saturate(ahead * 200.0 - 0.8));
      }
    }
    if (lost < 1.0h) {
      // Catmull-Rom's weights: of the first and the last sample -r (1 - f) and -r f, of the middle two together 1 + r;
      // one over that by its series. Without the four corners they add up to 1 - r.x r.y.
      const float2 g = q * u.out_size, t = floor(g - 0.5) + 0.5;
      const half2 f = half2(g - t), r = 0.5h * f * (1.0h - f), w0 = r * (f - 1.0h), w3 = -r * f, w12 = 1.0h + r;
      const half2 w2 = f * (0.5h + f * (2.0h - 1.5h * f));
      const float2 p0 = (t - 1.0) * u.out_per, p3 = (t + 2.0) * u.out_per,
                   p12 = (t + float2(w2 * (1.0h - r * (1.0h - r)))) * u.out_per;
      const half4 n2 = history.sample(li, p12);
      const half3 n0 = history.sample(li, float2(p12.x, p0.y)).rgb, n1 = history.sample(li, float2(p0.x, p12.y)).rgb,
                  n3 = history.sample(li, float2(p3.x, p12.y)).rgb, n4 = history.sample(li, float2(p12.x, p3.y)).rgb;
      const half3 before = (n0 * (w12.x * w0.y) + n1 * (w0.x * w12.y) + n2.rgb * (w12.x * w12.y) + n3 * (w3.x * w12.y) +
                            n4 * (w12.x * w3.y)) * (1.0h + r.x * r.y) - kGrey;
      // The box: mean and deviation of the five, from their differences to the first. (From the squares themselves a
      // plain area gets a deviation of up to 0.03 by rounding alone, and what passed in front of it stays that long.
      // Times 16: their squares are too small for a half else.)
      const half3 e1 = (c1 - c0) * 16.0h, e2 = (c2 - c0) * 16.0h, e3 = (c3 - c0) * 16.0h, e4 = (c4 - c0) * 16.0h;
      const half3 rise = (e1 + e2 + e3 + e4) * 0.2h;
      const half3 mean = c0 + rise * 0.0625h, sq = (e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4) * 0.2h;
      // Textures come smoothed, the outlines of things do not: where the distance jumps, half as much of a moving
      // frame, or its steps would show.
      const float jump = smoothstep(0.01, 0.05, (now - least) * far);
      const half wide = half(own ? u.gamma * mix(1.5, 0.6, jump) : mix(u.still, u.gamma, saturate(2.0 * moved)));
      const half3 box = sqrt(max(sq - rise * rise, 0.0h) * (wide * wide) + 5.0e-4h) * 0.0625h;  // half its size
      // The motion of what moves by itself is never quite right where two bones pull at one place (a jaw, a shoulder;
      // near the camera a pixel a frame): its outlines would become steps, darker or brighter by what the history lags
      // behind. So its history stays closer there, and around a smooth picture of this frame alone (the roots as
      // weights).
      const half3 middle = own ? (c0 + c1 * up2.x + c2 * down2.x + c3 * up2.y + c4 * down2.y) /
                                     (1.0h + up2.x + down2.x + up2.y + down2.y) : mean;
      // Brightness and colour each by itself. (Drawn towards the middle as one, a history that does not fit in one of
      // them loses the others too: beside a post as bright as a line on the road it turned into the post's colour in
      // the one frame that had both, and stayed so for twenty: dots along the outline.)
      half3 h = clamp(before, middle - box, middle + box);
      half reach = box.x;  // the ring's brightness is kept to the box as well: it may be of something else
      // What a body has just left begins with one frame, each column of pixels with another one: speckles instead of a
      // pavement's grooves, which the usual twentieth of every new frame would leave for twenty. So the next one counts
      // a third and about five more a fifth.
      const bool missed = any(abs(before - middle) > box);
      const float young = n2.a > 0.83h ? 0.35 : n2.a > 0.5h ? 0.2 : 0.0;
      state = n2.a > 0.83h || (n2.a > 0.5h && chance > 0.2) ? 2.0h / 3.0h : missed ? 1.0h / 3.0h : 0.0h;
      // A far wire, a mast, leaves are finer than a frame's pixels: many a frame misses them, and the box would take
      // them out of a history that needs many to have them: they come in pieces and flicker. So while the picture
      // hardly moves, what does not fit stays for one frame if it is as fine as that: it stands out from what the
      // history has round about it, which is as bright as this frame has it (a shadow that passes darkens it all).
      // Not where a thing close by was: that may have left.
      const half around = 0.25h * (n0.x + n1.x + n3.x + n4.x);
      if (missed && n2.a < 0.16h && moved < 0.75 && high < 1.05 * now + 0.004 && (own || all(had > 0.0h)) &&
          abs(before.x - around) > 0.35h * abs(around - middle.x)) {
        // Nor where a body was. (The lowest row of a wheel is as far away as the road and has no mark: the road's
        // points before it are the nearest there. The two rows above have it.)
        const half4 left = distance.gather(li, q + float2(-1.0, -1.5) * u.out_per);
        const half4 right = distance.gather(li, q + float2(1.0, -1.5) * u.out_per);
        if (own || all(min(left, right) > 0.0h)) h = before, reach = 1.0h;
      }
      const float most = mix(own ? 0.25 : u.w_max, 0.5 * u.w_max, jump);
      const float share = max(mix(u.w_min, most, saturate(moved * u.w_per_px)), young) *
                          (u.sure + u.surer * exp(-u.k * dot(d0, d0)));
      res = mix(h, res, half(saturate(share)));
      ring = clamp(around, middle.x - reach, middle.x + reach);
    }
    if (lost > 0.0h) {
      const half3 one = alone(color, at, half2(d0), c0, c1, c2, c3, c4);
      res = mix(res, one, lost), ring = mix(ring, one.x, lost);
      if (own || any(had < 0.0h)) state = max(state, lost);  // (not beside a wire: it slips, and would flicker)
    }
  }
  const half3 c = max(rgb(res), 0.0h);
  const half room = min(min(c.r, min(c.g, c.b)), 1.0h - max(c.r, max(c.g, c.b)));  // less near black and white
  const half more = (res.x - ring) * half(u.sharp) * saturate(0.25h + 4.0h * room);
  // The history's ten bits, rounded up or down by chance: a small share of a new frame would change nothing else.
  const float3 kept = float3(res + kGrey) + (chance - 0.5) * (1.0 / 1023.0);
  return {float4(kept, state), half4(saturate(c + more), 1.0h), half(own ? -now : now)};
}
)";

struct TaaUp {
  struct Params {
    float m[16];
    float in_size[2], in_per[2], out_size[2], out_per[2], ratio[2], jitter[2];
    float w_min, w_max, w_per_px, gamma, still, k, root, sure, surer, sharp, turn;
    uint32_t reset, reversed, pad[3];
  };
  static_assert(sizeof(Params) == 176);

  // The picture so far: its brightness and two colour differences, 32 bits a
  // pixel (64 cost the five reads of them 1.6 ms on a phone's GPU), and one
  // over the distance of what it shows.
  struct History {
    id<MTLTexture> color = nil, distance = nil;
  };
  static History MakeHistory(id<MTLDevice> dev, NSUInteger w, NSUInteger h) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGB10A2Unorm
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    History t;
    t.color = [dev newTextureWithDescriptor:d];
    d.pixelFormat = MTLPixelFormatR16Float;
    t.distance = [dev newTextureWithDescriptor:d];
    return t;
  }

  id<MTLLibrary> lib = nil;
  // The whole picture; and by tiles, those without a body and those with one.
  id<MTLRenderPipelineState> pipe[3] = {};
  // The bodies, each frame's in the next one: more than there are frames under way.
  static constexpr uint32_t kTurns = 5;
  id<MTLBuffer> moving[kTurns] = {};
  uint32_t turn = 0, frames = 0;

  bool SetUp(id<MTLDevice> dev, NSString** error) {
    NSError* err = nil;
    lib = [dev newLibraryWithSource:@(kTaaUpMsl) options:nil error:&err];
    if (!lib && error) *error = err.localizedDescription;
    return lib != nil;
  }
  bool Make(const History& history, MTLPixelFormat picture) {
    for (int i = 0; i < 3; i++) {
      const bool with = i == 2;
      MTLFunctionConstantValues* v = [MTLFunctionConstantValues new];
      [v setConstantValue:&with type:MTLDataTypeBool atIndex:0];
      MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
      d.vertexFunction = [lib newFunctionWithName:i ? @"taa_up_tiles_vs" : @"taa_up_vs" constantValues:v error:nil];
      d.fragmentFunction = [lib newFunctionWithName:@"taa_up_fs" constantValues:v error:nil];
      d.colorAttachments[0].pixelFormat = history.color.pixelFormat;
      d.colorAttachments[1].pixelFormat = picture;
      d.colorAttachments[2].pixelFormat = history.distance.pixelFormat;
      pipe[i] = [lib.device newRenderPipelineStateWithDescriptor:d error:nil];
    }
    return pipe[0] && pipe[1] && pipe[2];
  }

  // The scene's frame `color` with its `depth` and the last history `before`
  // to the new history and the picture, both of the picture's size. `bodies`:
  // what moves by itself (none: the camera's motion alone).
  void Encode(id<MTLCommandBuffer> cmd, id<MTLTexture> color, id<MTLTexture> depth, const History& before,
              const History& history, id<MTLTexture> picture, Params p, const BodyMotion::Found* bodies = nullptr) {
    if (!pipe[2] && !Make(history, picture.pixelFormat)) return;
    const float scale = float(color.width) / float(picture.width);
    p.in_size[0] = float(color.width), p.in_size[1] = float(color.height);
    p.out_size[0] = float(picture.width), p.out_size[1] = float(picture.height);
    for (int i = 0; i < 2; i++)
      p.in_per[i] = 1 / p.in_size[i], p.out_per[i] = 1 / p.out_size[i], p.ratio[i] = p.in_size[i] / p.out_size[i];
    p.k = 4.0f + 4.0f * (1.0f - scale), p.root = std::exp(-0.5f * p.k);  // the smaller the scene, the narrower
    p.sure = 0.2f, p.surer = 0.8f / 0.6f;                        // (0.6: its usual weight)
    p.turn = 0.618034f * float(frames++ % 1024);
    p.still = 2.0f * p.gamma;  // (a still picture flickers less so; what moves in it leaves no more behind)
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = history.color;
    rp.colorAttachments[1].texture = picture;
    rp.colorAttachments[2].texture = history.distance;
    for (int i = 0; i < 3; i++) {
      rp.colorAttachments[i].loadAction = MTLLoadActionDontCare;
      rp.colorAttachments[i].storeAction = MTLStoreActionStore;
    }
    id<MTLRenderCommandEncoder> e = TimedRender(cmd, rp, "taa up");
    [e setFragmentTexture:color atIndex:0];
    [e setFragmentTexture:depth atIndex:1];
    [e setFragmentTexture:before.color atIndex:2];
    [e setFragmentTexture:before.distance atIndex:3];
    [e setFragmentBytes:&p length:sizeof p atIndex:0];
    if (bodies && bodies->count > 0) {
      static_assert(sizeof *bodies == 64 + 2 * 2306 + 12284 + 16 + 256 * 112);  // (as the shader has it)
      id<MTLBuffer> __strong& own = moving[turn++ % kTurns];
      if (!own) own = [lib.device newBufferWithLength:sizeof *bodies options:MTLResourceStorageModeShared];
      if (!own) return [e endEncoding];
      std::memcpy(own.contents, bodies, sizeof *bodies - size_t(BodyMotion::kBodies - bodies->count) * 112);
      [e setVertexBuffer:own offset:0 atIndex:1];
      [e setFragmentBuffer:own offset:0 atIndex:1];
      for (int i = 1; i < 3; i++) {
        [e setRenderPipelineState:pipe[i]];
        [e drawPrimitives:MTLPrimitiveTypeTriangle
              vertexStart:0
              vertexCount:BodyMotion::kDown * BodyMotion::kAcross / 4 * 6];
      }
    } else {
      [e setRenderPipelineState:pipe[0]];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [e endEncoding];
  }
};

}  // namespace recomp::gfx
