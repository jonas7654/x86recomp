#pragma once
// Eighth version (2026-12-22, night): the seventh version's picture at two thirds of its cost. What stays with the camera (the player's car, the figure on
// foot) is told by distance, not by brightness: the distance every point had in the picture before (1/m, 1/4 size) is compared with what it would be if it
// belonged to the world and if it stayed with the camera. On flat ground both fit: there fi_ground_fs decides point by point.
// Steps, one compute encoder, the finished picture and the depth are read once: luma (1/4: brightness, distance; 1/2: distance of the nearest of four);
// search (1/16) the small movement of what stays with the camera, and of upright things that move on their own (Traffic); agree (1/16) a vote among the
// tiles, and which are near the car; object (1/4) where that holds; half (1/2) the movement of every point; tile, reach (1/16) what may cover what, and
// where nothing does. Then, when the display gets its picture, straight into it: fi_mark_vs marks the difficult tiles in the depth, fi_plain_fs draws the
// others, fi_full_fs these, fi_ground_fs the road around the car.
inline constexpr char kFiShader8[] = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; float2 uv; };
struct P { float4x4 m; float2 size; uint reversed, pad; float near_plane, far_plane, max_still, edges; float2 open; };
vertex V fi_vs(uint i [[vertex_id]]) {
  V o; o.uv = float2((i << 1) & 2, i & 2);
  o.pos = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
  return o;
}
constexpr sampler s(filter::linear, address::clamp_to_edge), n(filter::nearest, address::clamp_to_edge);
static float2 Cam(constant P& p, float2 uv, float d) {  // previous - now, texture coordinates
  float4 q = p.m * float4(uv.x * 2 - 1, 1 - uv.y * 2, d, 1);
  return float2(q.x / q.w * 0.5 + 0.5, 0.5 - q.y / q.w * 0.5) - uv;
}
static float Far(constant P& p, float d) { return p.reversed ? 1 - d : d; }  // 0 close, 1 far away
static float Metres(constant P& p, float d) { return p.near_plane / max(1 - Far(p, d) * (p.far_plane - p.near_plane) / p.far_plane, 1e-6); }
static float Closest(constant P& p, depth2d<float> depth, float2 uv) {
  float4 g = depth.gather(n, uv);
  float2 a = p.reversed ? max(g.xy, g.zw) : min(g.xy, g.zw);
  return p.reversed ? max(a.x, a.y) : min(a.x, a.y);
}
static float Near(constant P& p, float d) { return (1 - Far(p, d) * (p.far_plane - p.near_plane) / p.far_plane) / p.near_plane; }  // 1/m; linear on flat surfaces
static float Back(constant P& p, float iz) { const float far = (1 - iz * p.near_plane) * p.far_plane / (p.far_plane - p.near_plane); return p.reversed ? 1 - far : far; }  // 1/m -> depth
// The distance picture of this frame (1/4 size, 1/m) in place of the depth itself: 0.3 MB to read instead of 8. In whole points of it, so that places
// and distances belong together.
static float2 Snap(float2 uv, float2 size) { return (floor(uv * size * 0.25) + 0.5) * 4 / size; }
// The same brightness from the half-size one, where the sharpening wrote that (frame_generation.h): each point the mean of its four.
kernel void fi_less_cs(uint2 at [[thread_position_in_grid]], texture2d<half> two [[texture(0)]], texture2d<half, access::write> luma [[texture(8)]]) {
  luma.write(half4(dot(two.gather(n, (float2(at) + 0.5) / float2(luma.get_width(), luma.get_height())), half4(0.25h))), at);
}
// One 4x4 block of the picture: its brightness, its distance (1/m, one point) and the nearest of each four points (half size). So the depth is read once.
kernel void fi_luma_cs(uint2 at [[thread_position_in_grid]], texture2d<half> cur [[texture(0)]], depth2d<float> depth [[texture(1)]], constant P& p [[buffer(0)]],
                       texture2d<half, access::write> luma [[texture(8)]], texture2d<half, access::write> z [[texture(9)]], texture2d<half, access::write> hz [[texture(10)]]) {
  const half3 l(0.25h, 0.5h, 0.25h); const float2 o = 1 / p.size, uv = (float2(at) + 0.5) * 4 * o; half v = 0; float4 g[4];
#pragma unroll
  for (int i = 0; i < 4; i++) { const float2 u = uv + float2(i % 2 * 2 - 1, i / 2 * 2 - 1) * o; v += dot(cur.sample(s, u).rgb, l); g[i] = depth.gather(n, u); }
#pragma unroll
  for (uint i = 0; i < 4; i++) { const float2 a = p.reversed ? max(g[i].xy, g[i].zw) : min(g[i].xy, g[i].zw); hz.write(half4(half(Near(p, p.reversed ? max(a.x, a.y) : min(a.x, a.y)))), at * 2 + uint2(i % 2, i / 2)); }
  luma.write(half4(v * 0.25h), at); z.write(half4(half(Near(p, g[3].w))), at);  // g[3].w: the point just right of and below the middle
}
// Relative error of the distance the point had in the picture before: x if it belongs to the world, y if it stayed with the camera (moving by `own`).
static float2 Fit(constant P& p, texture2d<half> zp, float2 uv, float d, float iz, float2 own) {
  float4 q = p.m * float4(uv.x * 2 - 1, 1 - uv.y * 2, d, 1);
  float2 then = float2(q.x / q.w * 0.5 + 0.5, 0.5 - q.y / q.w * 0.5);
  return abs(float2(zp.sample(s, then).x * q.w, zp.sample(n, uv + own).x) / iz - 1);
}
constant float2 kPts[12] = {float2(-6, -6), float2(-2, -6), float2(6, -6), float2(-6, -2), float2(2, -2), float2(6, -2),  // 12 of the 16 points of the
                            float2(-6, 2), float2(-2, 2), float2(6, 2), float2(-6, 6), float2(2, 6), float2(6, 6)};        // 1/4 pictures in a tile; * 3: too
// One tile (16x16): the small movement on the screen of what stays with the camera there; w = 1 if there is any. Brightness without its mean, so
// that light and shade do not matter much; where nothing fits, the movement of the frame before.
static float4 Attached(float2 uv, thread const float (&d)[12], texture2d<half> cur, texture2d<half> prev, texture2d<float> before, texture2d<half> zp, constant P& p) {
  const float2 px = 1 / p.size; const float4 old = before.sample(n, uv); const float2 was = old.w > 0 ? old.xy : float2(0);
  half c[12], g[12], count = 0, mean = 0; float3 o[12];
#pragma unroll
  for (int i = 0; i < 12; i++) { const float2 u = uv + kPts[i] * px; o[i] = float3(Fit(p, zp, u, d[i], Near(p, d[i]), was), cur.sample(s, u).x); }
#pragma unroll
  for (int i = 0; i < 12; i++) { g[i] = Near(p, d[i]) * p.max_still >= 1 && o[i].x > 0.012 && o[i].y < 0.03 ? 1 : 0; c[i] = half(o[i].z); mean += c[i] * g[i]; count += g[i]; }
  if (count < 8) return 0;  // a clear majority: single leaves fit by chance
  mean /= count;
  float2 best = 0; half low = 1e3h;
  for (float step = 4; step >= 1; step *= 0.5) {
    const int r = step > 3 ? 2 : 1; float2 centre = best;
    for (int y = -r; y <= r; y++) for (int x = -r; x <= r; x++) {
      const float2 mv = centre + float2(x, y) * step * px; half b[12], m = 0, e = 0;
#pragma unroll
      for (int i = 0; i < 12; i++) b[i] = prev.sample(s, uv + kPts[i] * px + mv).x;
#pragma unroll
      for (int i = 0; i < 12; i++) m += b[i] * g[i];
      m /= count;
#pragma unroll
      for (int i = 0; i < 12; i++) e += g[i] * abs((c[i] - mean) - (b[i] - m));
      e = e / count + half(length(float2(x, y))) * 0.0004h;
      if (e < low) low = e, best = mv;
    }
  }
  if (low > 0.03h) best = was;
  // the player's car was here in the picture before too, something flying past was not
  float seen = 0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) seen += before.sample(n, uv + float2(x, y) * 16 * px).z;
  half contrast = 0; for (int i = 0; i < 12; i++) contrast += g[i] * abs(c[i] - mean);
  return float4(best, 1, seen >= 4 ? 2 + contrast / count : 0);
}
// Around one tile (40x40): something upright that moves on its own (another car), up to kTraffic metres away: the best of all movements it
// could have made (1.1 m a frame), by brightness and by distance. Only points as far away as the middle count: so the road never does, it is
// flat. 0 if the camera explains the place, if it was covered before, or if nothing fits.
constant float kTraffic = 45;
struct Points { half c[24], g[24]; float m[24]; float mid; };  // brightness, counts or not, metres
// How badly a movement fits: brightness, and the shape in depth (all points nearer or farther by the same share: it may come closer).
// By every `step`-th point, a point on average. Without branches: so the points are fetched together.
template <int step> static half Misfit(thread const Points& a, texture2d<half> prev, texture2d<half> zp, float2 uv, float2 px, float2 mv) {
  half e = 0, k = 0; float r[24 / step], mean = 0; half b[24 / step];
#pragma unroll
  for (int i = 0; i < 24 / step; i++) {
    const int q = i * step; const float2 u = uv + kPts[q % 12] * (q < 12 ? 1.0 : 3.0) * px + mv;
    b[i] = prev.sample(s, u).x; r[i] = zp.sample(n, u).x;
  }
#pragma unroll
  for (int i = 0; i < 24 / step; i++) { const int q = i * step; e += a.g[q] * abs(a.c[q] - b[i]); r[i] = clamp(r[i] * a.m[q] - 1, -0.5, 0.5); mean += r[i] * a.g[q]; k += a.g[q]; }
  mean /= max(k, 1.0h);
#pragma unroll
  for (int i = 0; i < 24 / step; i++) e += a.g[i * step] * half(min(abs(r[i] - mean), 0.1)) * 0.6h;
  return k < 5 || abs(mean) > 2.2 * a.mid + 0.02 ? 1e2h : e / k;
}
static float4 Traffic(float2 uv, texture2d<half> zc, texture2d<half> cur, texture2d<half> prev, texture2d<half> zp, constant P& p) {
  const uint2 at = uint2(uv * p.size / 16); const float turn = (at.x + at.y) & 1 ? 8 : 0;  // each tile tries every other movement, fi_agree_fs puts them together
  const float2 px = 1 / p.size; const float mid = zc.sample(n, uv).x; if (mid * kTraffic < 1) return 0;
  float slope = 0, sum = 0;  // the ground gets nearer from top to bottom, an upright side does not
  for (int i = 0; i < 12; i++) { const float2 u = Snap(uv + kPts[i] * 1.6 * px, p.size); const float r = zc.sample(n, u).x / mid - 1, dy = (u.y - uv.y) * p.size.y; if (abs(r) < 0.25) slope += r * dy, sum += dy * dy; }
  if (sum > 0 && slope / sum * mid > 0.00025) return 0;  // half the slope of a road 1.5 m below the camera
  Points a; a.mid = mid; half cam = 0, count = 0; float d[24]; float4 o[24];
#pragma unroll
  for (int i = 0; i < 24; i++) d[i] = Back(p, zc.sample(n, uv + kPts[i % 12] * (i < 12 ? 1.0 : 3.0) * px).x);
#pragma unroll
  for (int i = 0; i < 24; i++) {
    const float2 u = uv + kPts[i % 12] * (i < 12 ? 1.0 : 3.0) * px; const float4 q = p.m * float4(u.x * 2 - 1, 1 - u.y * 2, d[i], 1);
    const float2 then = float2(q.x / q.w * 0.5 + 0.5, 0.5 - q.y / q.w * 0.5);
    o[i] = float4(cur.sample(s, u).x, prev.sample(s, then).x, zp.sample(n, then).x * q.w, all(u == saturate(u)) ? 1 : 0);
  }
#pragma unroll
  for (int i = 0; i < 24; i++) {
    const float iz = Near(p, d[i]), e = o[i].z / max(iz, 1e-6) - 1; a.m[i] = 1 / max(iz, 1e-6); a.c[i] = half(o[i].x);
    a.g[i] = o[i].w > 0 && abs(iz / mid - 1) < 0.05 && e < 0.06 ? 1 : 0;  // e: something nearer was there, this comes out from behind it
    count += a.g[i]; cam += a.g[i] * (half(abs(o[i].x - o[i].y)) + half(min(abs(e), 0.1)) * 0.6h);
  }
  cam /= max(count, 1.0h); if (count < 17 || cam < 0.016h) return 0;
  const float reach = min(1.1 * mid * p.size.y * 1.2, 144.0), up = min(reach * 0.25, 15.0);  // pixels a frame; 1.2: 1 / (2 tan(fov / 2)) at 45 degrees
  const float2 with = Cam(p, uv, Back(p, mid));  // around the camera's movement
  float2 best = 0; half low = 1e3h;
  for (float x = turn - ceil(reach / 16) * 16; x <= reach; x += 16) {
    const float2 mv = with + float2(x, 0) * px; const half e = Misfit<3>(a, prev, zp, uv, px, mv);
    if (e < low) low = e, best = mv;
  }
  float2 centre = best;
  if (up >= 8) for (int i = 0; i < 6; i++) {  // up and down there, and half a step to the side
    const float2 mv = centre + float2((i % 3 - 1) * 8, i < 3 ? -8 : 8) * px; const half e = Misfit<3>(a, prev, zp, uv, px, mv);
    if (e < low) low = e, best = mv;
  }
  centre = best; low = 1e3h;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { const float2 mv = centre + float2(x, y) * 4 * px; const half e = Misfit<2>(a, prev, zp, uv, px, mv); if (e < low) low = e, best = mv; }
  centre = best;
  for (int i = 0; i < 4; i++) { const float2 mv = centre + float2(i < 2 ? i * 2 - 1 : 0, i < 2 ? 0 : i * 2 - 5) * 1.5 * px; const half e = Misfit<2>(a, prev, zp, uv, px, mv); if (e < low) low = e, best = mv; }
  low = Misfit<1>(a, prev, zp, uv, px, best);
  return low < cam * 0.8h && length((best - with) * p.size) > 3 ? float4(best, 0, 1.2) : float4(0);  // fi_agree_fs has the last word
}
// One tile (16x16): the difference of the two pictures with the movement of the camera, and the best movement near none and near the camera's.
static float4 fi_search_at(V in, texture2d<half> zc, texture2d<half> cur, texture2d<half> prev, texture2d<float> before, texture2d<half> zp, constant P& p, bool stay = true) {
  const float2 px = 1 / p.size; float ds[12], top = 0; int near = 0;
#pragma unroll
  for (int i = 0; i < 12; i++) { const float iz = zc.sample(n, in.uv + kPts[i] * px).x; ds[i] = Back(p, iz); top = max(top, iz); near += iz * p.max_still >= 1 ? 1 : 0; }
  if (top * kTraffic < 1) return 0;  // far away
  if (stay && near >= 8) { const float4 sure = Attached(in.uv, ds, cur, prev, before, zp, p); if (sure.z > 0) return sure; }  // the distance settles it
  half c[12]; half cam = 0; float2 mid = 0; float close = 2;
  for (int i = 0; i < 12; i++) {
    float2 u = in.uv + kPts[i] * px; float d = ds[i]; float2 mv = Cam(p, u, d);
    c[i] = cur.sample(s, u).x; cam += abs(c[i] - prev.sample(s, u + mv).x);
    if (Far(p, d) < close) close = Far(p, d), mid = mv;
  }
  const float m = Metres(p, p.reversed ? 1 - close : close);
  if (m > kTraffic) return 0;  // far away
  if (m > p.max_still) return cam < 0.12h ? float4(0) : Traffic(in.uv, zc, cur, prev, zp, p);  // the camera explains it: most tiles end here
  half none = 0;
  for (int i = 0; i < 12; i++) none += abs(c[i] - prev.sample(s, in.uv + kPts[i] * px).x);
  if (cam < 0.10h) return float4(0, 0, none < cam + 0.02h ? 1 : 0, 0);  // the camera explains it; standing still might too
  float2 best = 0; half low = 1e3h;
  for (int start = 0; start < 1; start++) {  // near none: the player's car
    float2 at = start ? mid : float2(0); half here = 1e3h;
    for (float step = 4; step >= 1; step *= 0.5) {
      const int r = step > 3 ? 2 : 1; float2 centre = at;
      for (int y = -r; y <= r; y++) for (int x = -r; x <= r; x++) {
        float2 mv = centre + float2(x, y) * step * px; half e = 0;
        for (int i = 0; i < 12; i++) e += abs(c[i] - prev.sample(s, in.uv + kPts[i] * px + mv).x);
        e += half(length(float2(x, y))) * 0.004h;
        if (e < here) here = e, at = mv;
      }
    }
    if (here < low) low = here, best = at;
  }
  const float raw = low < 0.36h && low + 0.03h < cam * 0.5h ? 1 : 0;
  // z: found now; w: and here or next to it in the frame before too. What stays with the camera (the player's car) is found every time,
  // the background coming out behind something that flies past is not.
  float was = 0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) was += before.sample(n, in.uv + float2(x, y) * 16 * px).z;
  if (raw == 0 || was < 2) { const float4 other = Traffic(in.uv, zc, cur, prev, zp, p); if (other.w > 0) return float4(other.xy, max(raw, low < cam ? 1.0 : 0.0), other.w); }
  return float4(best, max(raw, low < cam + 0.0h ? 1.0 : 0.0), was >= 2 ? raw : 0);
}
// Tiles that move on their own have to agree: the movement most of the 5x5 tiles around share (at least 3), for the whole of the vehicle,
// also where a tile alone found nothing. What stays with the camera is passed on as it is.
static float4 fi_agree_at(V in, texture2d<float> tiles, constant P& p) {
  const float2 px = 1 / p.size; float4 own = tiles.sample(n, in.uv); float car = own.w;
#pragma unroll
  for (int i = 0; i < 15; i++) car = max(car, tiles.sample(n, in.uv + float2(i % 3 * 3 - 3, i / 3 * -2 + 1) * 16 * px).w);
  own.z = car > 1.5 ? 1 : 0;  // the player's car is here, or up to 7 tiles above: its shadow may lie here
  if (own.w > 1.5 || (own.w > 0 && own.w < 1.1)) return own;
  float3 v[25]; float any = 0;
#pragma unroll
  for (int i = 0; i < 25; i++) {
    const float2 u = in.uv + float2(i % 5 - 2, i / 5 - 2) * 16 * px; const float4 c = tiles.sample(n, u);
    v[i] = float3(c.xy * p.size, c.w > 1.1 && c.w < 1.5 && all(u == saturate(u)) ? 1 : 0); any += v[i].z;
  }
  if (any < 3) return float4(0, 0, own.z, 0);
  float most = 0; float2 mv = 0;
#pragma unroll
  for (int i = 0; i < 9; i++) {
    const int at = (i / 3 + 1) * 5 + i % 3 + 1; float with = 0; float2 sum = 0;
#pragma unroll
    for (int j = 0; j < 25; j++) { const float2 off = abs(v[at].xy - v[j].xy); const float k = max(off.x, off.y) < 5 ? v[j].z : 0.0; with += k; sum += v[j].xy * k; }
    with *= v[at].z;
    if (with > most) most = with, mv = sum / with;
  }
  return most >= 3 ? float4(mv * px, own.z, 1.2) : float4(0, 0, own.z, 0);
}
// The player's car is one stiff body: one turn and one shift for all of it (from this picture to the one before), so that wheels, windows and edges go
// along with it. Found by laying its distances over those of the picture before (reflections and shadows wander over the paint, the distances know
// nothing of them), with some help from the brightness, which alone tells how far a flat side has slid: the points of the tiles that stay with the camera,
// in a few steps from the turn and the shift that fit best. out: three rows of the turn, each with its shift (then = r * now + t); last the share of the
// points that fit (0: do not use it), how many there are, one over the distance up to which it reaches, how far the brightness is off.
static float3 Place(constant P& p, float2 uv, float iz) { return float3((uv.x * 2 - 1) * p.open.x, (1 - uv.y * 2) * p.open.y, 1) / iz; }
static float3 Seen(constant P& p, float3 a) { return float3(a.x / (a.z * p.open.x) * 0.5 + 0.5, 0.5 - a.y / (a.z * p.open.y) * 0.5, 1 / a.z); }  // where in the picture, 1/m
constant float kLuma = 0.4, kLumaStart = 0.1, kReach = 1.8, kFrom = 5;
constant uint kEach = 2;  // points a thread, at most
struct Pt { packed_float3 at; packed_float2 mv; float l; };  // where it is, how its tile alone says it moved, its brightness
static float3x3 Back3(float3 d, float3 o) {  // the inverse of a symmetric matrix: xx, yy, zz and xy, xz, yz
  const float3 a(d.y * d.z - o.z * o.z, o.y * o.z - o.x * d.z, o.x * o.z - o.y * d.y), b(d.x * d.z - o.y * o.y, d.x * d.y - o.x * o.x, o.x * o.y - d.x * o.z);
  return float3x3(a, float3(a.y, b.x, b.z), float3(a.z, b.z, b.y)) * (1 / dot(float3(d.x, o.x, o.y), a));
}
constant float2 kQ[4] = {float2(-6, -2), float2(2, -6), float2(6, 2), float2(-2, 6)};
kernel void fi_body_cs(uint i [[thread_index_in_threadgroup]], uint many [[threads_per_threadgroup]], uint g [[simdgroup_index_in_threadgroup]], uint gs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       texture2d<float> tiles [[texture(0)]], texture2d<half> zc [[texture(1)]], texture2d<half> zp [[texture(2)]], texture2d<half> cur [[texture(3)]], texture2d<half> prev [[texture(4)]],
                       constant P& p [[buffer(0)]], threadgroup float* sums [[threadgroup(0)]], threadgroup float4* pose [[threadgroup(1)]], threadgroup Pt* list [[threadgroup(2)]], texture2d<float, access::write> out [[texture(8)]]) {
  // Which points: a bit for each, four a tile. Then each thread takes up to kEach of them (every second, third, ... if there are more): no thread waits
  // for one that has more, and none needs a list of its own.
  const uint w = tiles.get_width(), all = w * tiles.get_height(); const float2 o = 4 / p.size; uint4 bits = 0; float2 far = 0;
  for (uint k = i, b = 0; k < all && b < 128; k += many, b += 4) {
    const uint2 at(k % w, k / w); const float4 kind = tiles.read(at); if (kind.w < 1.5 && kind.z == 0) continue;  // the car's tiles and those around them: a side that turns along was not told before
    for (uint j = 0; j < 4; j++) {
      const float2 uv = ((float2(at) + 0.5) * 16 + kQ[j]) / p.size; const float iz = zc.sample(n, uv).x; if (iz * p.max_still < 1 || any(uv != saturate(uv))) continue;
      if (Fit(p, zp, uv, Back(p, iz), iz, 0).x < 0.012) continue;  // the world explains it
      bits[(b + j) >> 5] |= 1u << ((b + j) & 31); far += float2(iz, 1);
    }
  }
  // First how far away it is on the whole: what is more than kReach times as far (another car that drives along) does not belong to it.
  far = simd_sum(far); if (simd_is_first()) sums[g * 2] = far.x, sums[g * 2 + 1] = far.y;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  far = 0; for (uint k = 0; k < gs; k++) far += float2(sums[k * 2], sums[k * 2 + 1]);
  const float most = kReach * far.y / max(far.x, 1e-6);
  if (far.y < 200 || most < kFrom) { if (i == 0) out.write(float4(0), uint2(3, 0)); return; }  // on foot: the camera is nearer, and nobody is stiff
  uint mine = 0;
  for (int q = 0; q < 4; q++) for (uint m = bits[q]; m; m &= m - 1) {
    const uint b = ctz(m), k = i + (q * 8 + (b >> 2)) * many;
    if (zc.sample(n, ((float2(k % w, k / w) + 0.5) * 16 + kQ[b & 3]) / p.size).x * most > 1) mine++; else bits[q] &= ~(1u << b);
  }
  uint at0 = simd_prefix_exclusive_sum(mine), sum = simd_sum(mine);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_is_first()) sums[g] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0; for (uint k = 0; k < gs; k++) { const uint v = uint(sums[k]); if (k < g) at0 += v; sum += v; }
  const uint every = max((sum + kEach * many - 1) / (kEach * many), 1u), used = (sum + every - 1) / every;
  for (int q = 0; q < 4; q++) for (uint m = bits[q]; m; m &= m - 1, at0++) if (at0 % every == 0) {
    const uint b = ctz(m), k = i + (q * 8 + (b >> 2)) * many; const uint2 at(k % w, k / w);
    const float2 uv = ((float2(at) + 0.5) * 16 + kQ[b & 3]) / p.size; const float4 kind = tiles.read(at);
    list[at0 / every] = Pt{Place(p, uv, zc.sample(n, uv).x), kind.w > 1.5 ? kind.xy : float2(9), float(cur.sample(s, uv).x)};
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 mid = 0; for (uint k = i; k < used; k += many) mid += float4(list[k].at, 1);
  mid = simd_sum(mid); if (simd_is_first()) for (int q = 0; q < 4; q++) sums[g * 4 + q] = mid[q];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i == 0) { float4 v = 0; for (uint k = 0; k < gs; k++) v += float4(sums[k * 4], sums[k * 4 + 1], sums[k * 4 + 2], sums[k * 4 + 3]); pose[4] = float4(v.xyz / max(v.w, 1.0), v.w); pose[3] = 0; pose[0] = float4(1, 0, 0, 0), pose[1] = float4(0, 1, 0, 0), pose[2] = float4(0, 0, 1, 0); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float3 c = pose[4].xyz;
  // where to begin: the best of 9 turns to the side with 9 shifts each (the car steers and slides), then of 7 turns up or down with 7 shifts
  for (int part = 0; part < 2; part++) {
    const int nt = part ? 7 : 9; const float2 step = part ? float2(0.0131, 0.03) : float2(0.0175, 0.05); const float3 t0(pose[3].x, pose[3].y, 0); const float yaw = pose[3].z;
    const float ya = part ? yaw : 0, cy = cos(ya), sy = sin(ya);
    for (int q = 0; q < nt * 9; q += 3) {  // three shifts at a time: a thread waits for its samples only once
      const float by = (q / 9 - nt / 2) * step.x, co = part ? cy : cos(by), si = part ? sy : sin(by), cp = part ? cos(by) : 1, sp = part ? sin(by) : 0; float3 e = 0;
      for (uint k = i; k < used; k += many) {
        const float3 b = float3(list[k].at) - c, r1(co * b.x + si * b.z, b.y, co * b.z - si * b.x), r2 = float3(r1.x, cp * r1.y - sp * r1.z, sp * r1.y + cp * r1.z) + c + (part ? t0 : float3(0));
        const float3 to = (float3(q % 9, q % 9 + 1, q % 9 + 2) - 4) * step.y, side = part ? float3(0, 1, 0) : float3(1, 0, 0), a0 = Seen(p, r2 + side * to.x), a1 = Seen(p, r2 + side * to.y), a2 = Seen(p, r2 + side * to.z);
        const float3 z(zp.sample(s, a0.xy).x, zp.sample(s, a1.xy).x, zp.sample(s, a2.xy).x), l(prev.sample(s, a0.xy).x, prev.sample(s, a1.xy).x, prev.sample(s, a2.xy).x);
        const float3 off = (z / float3(a0.z, a1.z, a2.z) - 1) / 0.05; e += off * off / (1 + off * off) + kLumaStart * min(abs(l - list[k].l) * 10, 1.0);
      }
      e = simd_sum(e); if (simd_is_first()) sums[g * 81 + q] = e.x, sums[g * 81 + q + 1] = e.y, sums[g * 81 + q + 2] = e.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0) {
      float low = 1e9; int best = nt / 2 * 9 + 4; for (int q = 0; q < nt * 9; q++) { float v = simd_sum(lane < gs ? sums[lane * 81 + q] : 0.0); v += length(float2(q / 9 - nt / 2, q % 9 - 4)) * 0.0005 * used; if (v < low) low = v, best = q; }
      const float by = (best / 9 - nt / 2) * step.x, to = (best % 9 - 4) * step.y;
      if (!simd_is_first()) {}
      else if (part == 0) pose[3] = float4(to, 0, by, 0);
      else {
        const float co = cos(yaw), si = sin(yaw), cp = cos(by), sp = sin(by);  // up or down after the side
        pose[0] = float4(co, 0, si, t0.x), pose[1] = float4(sp * si, cp, -sp * co, to), pose[2] = float4(-cp * si, sp, cp * co, 0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float2 good = 0;
  for (int round = 0; round < 16; round++) {
    const float3 rx = pose[0].xyz, ry = pose[1].xyz, rz = pose[2].xyz, t(pose[0].w, pose[1].w, pose[2].w); const float wide = max(4.0 / float(1 << (round / 4)), 0.7);
    float4 part[7] = {}; good = 0;
    for (uint k = i; k < used; k += many) {
      const float3 b = float3(list[k].at) - c, now = float3(dot(rx, b), dot(ry, b), dot(rz, b)) + c + t, at = Seen(p, now);
      if (any(at.xy != saturate(at.xy))) continue;
      const float zx = zp.sample(s, at.xy + float2(o.x, 0) * 0.5).x - zp.sample(s, at.xy - float2(o.x, 0) * 0.5).x, zy = zp.sample(s, at.xy + float2(0, o.y) * 0.5).x - zp.sample(s, at.xy - float2(0, o.y) * 0.5).x, z = zp.sample(s, at.xy).x;
      const float lx = prev.sample(s, at.xy + float2(o.x, 0) * 0.5).x - prev.sample(s, at.xy - float2(o.x, 0) * 0.5).x, ly = prev.sample(s, at.xy + float2(0, o.y) * 0.5).x - prev.sample(s, at.xy - float2(0, o.y) * 0.5).x;
      const float ez = (z * now.z - 1) / 0.01, el = (float(prev.sample(s, at.xy).x) - list[k].l) / 0.04;
      const float2 dx = float2(0.5 / (p.open.x * now.z), -0.5 / (p.open.y * now.z)), gz = float2(zx, zy) / o * dx * now.z / 0.01, gl = float2(lx, ly) / o * dx / 0.04;
      const float3 jz = float3(gz, -dot(gz, now.xy) / now.z + z / 0.01), jl = float3(gl, -dot(gl, now.xy) / now.z);
      const float cz = 1 / (1 + ez * ez / (wide * wide * 4)), cl = 1 / (1 + el * el / (wide * wide)); const float2 m = float2(cz * cz, cl * cl * kLuma);
      good += float2(abs(ez) < 2.5 ? 1 : 0, 1);
      // the equations of all points together: turn by turn, turn by shift, shift by shift, and the right side
      const float3 arm = now - t - c, vz = cross(arm, jz), vl = cross(arm, jl), wz = m.x * vz, wl = m.y * vl, uz = m.x * jz, ul = m.y * jl, r1 = wz * ez + wl * el, r2 = uz * ez + ul * el;
      part[0] += float4(wz * vz + wl * vl, r1.x), part[1] += float4(wz.xxy * vz.yzz + wl.xxy * vl.yzz, r1.y), part[2] += float4(wz.x * jz + wl.x * jl, r1.z), part[3] += float4(wz.y * jz + wl.y * jl, r2.x);
      part[4] += float4(wz.z * jz + wl.z * jl, r2.y), part[5] += float4(uz * jz + ul * jl, r2.z), part[6] += float4(uz.xxy * jz.yzz + ul.xxy * jl.yzz, 0);
    }
    threadgroup float4* four = (threadgroup float4*)sums;
    for (int q = 0; q < 7; q++) { const float4 a = simd_sum(part[q]); if (simd_is_first()) four[g * 7 + q] = a; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g == 0 && used > 100) {  // one group of threads adds up and solves, all in registers
      float4 a[7]; for (int q = 0; q < 7; q++) a[q] = simd_sum(lane < gs ? four[lane * 7 + q] : float4(0));
      const float3x3 ti = Back3(a[0].xyz * 1.01 + 0.5 * used + 1e-6, a[1].xyz), h(a[2].xyz, a[3].xyz, a[4].xyz);  // h[turn][shift]
      const float3 b1(a[0].w, a[1].w, a[2].w), b2(a[3].w, a[4].w, a[5].w), hx(h[0].x, h[1].x, h[2].x), hy(h[0].y, h[1].y, h[2].y), hz(h[0].z, h[1].z, h[2].z), kx = ti * hx, ky = ti * hy, kz = ti * hz;
      const float3x3 si2 = Back3(a[5].xyz * 1.01 + 0.05 * used + 1e-6 - float3(dot(hx, kx), dot(hy, ky), dot(hz, kz)), a[6].xyz - float3(dot(hx, ky), dot(hx, kz), dot(hy, kz)));
      const float3 shift = si2 * (float3(dot(kx, b1), dot(ky, b1), dot(kz, b1)) - b2);
      const float3 turn = -(ti * b1) - kx * shift.x - ky * shift.y - kz * shift.z; const float by = min(length(turn), 0.05); const float3 axis = by > 1e-7 ? normalize(turn) : float3(0, 0, 1); const float co = cos(by), si = sin(by);
      float3 col[3] = {float3(rx.x, ry.x, rz.x), float3(rx.y, ry.y, rz.y), float3(rx.z, ry.z, rz.z)};
      for (int k = 0; k < 3; k++) col[k] = col[k] * co + cross(axis, col[k]) * si + axis * dot(axis, col[k]) * (1 - co);
      const float3 to = t + shift;
      if (simd_is_first()) pose[0] = float4(col[0].x, col[1].x, col[2].x, to.x), pose[1] = float4(col[0].y, col[1].y, col[2].y, to.y), pose[2] = float4(col[0].z, col[1].z, col[2].z, to.z);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Does the picture say so too? The brightness it leads to against that of the tiles' own movements (found by brightness): much worse, and it is not used.
  float3 look = 0;
  { const float3 rx = pose[0].xyz, ry = pose[1].xyz, rz = pose[2].xyz, t(pose[0].w, pose[1].w, pose[2].w);
    for (uint k = i; k < used; k += many) if (list[k].mv.x < 5) {
      const float lum = list[k].l; const float3 my = list[k].at, b = my - c, at = Seen(p, float3(dot(rx, b), dot(ry, b), dot(rz, b)) + c + t);
      look += float3(min(abs(float(prev.sample(s, at.xy).x) - lum), 0.25), min(abs(float(prev.sample(s, Seen(p, my).xy + float2(list[k].mv)).x) - lum), 0.25), 1);
    } }
  const float4 end = simd_sum(float4(good, look.xy)); const float seen = simd_sum(look.z); if (simd_is_first()) { for (int q = 0; q < 4; q++) sums[g * 5 + q] = end[q]; sums[g * 5 + 4] = seen; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i == 0) { float2 v = 0, lk = 0; float many_ = 0; for (uint k = 0; k < gs; k++) v += float2(sums[k * 5], sums[k * 5 + 1]), lk += float2(sums[k * 5 + 2], sums[k * 5 + 3]), many_ += sums[k * 5 + 4];
    lk /= max(many_, 1.0);
    // written so that then = r * now + t, without the middle
    for (int k = 0; k < 3; k++) out.write(float4(pose[k].xyz, pose[k].w + c[k] - dot(pose[k].xyz, c)), uint2(k, 0));
    out.write(float4(lk.x < 1.5 * lk.y + 0.005 ? v.x / max(v.y, 1.0) : 0.0, sum, 1 / max(most, 1e-6), lk.x), uint2(3, 0)); }
}
static float4 fi_object_at(V in, texture2d<half> zc, texture2d<half> cur, texture2d<half> prev, texture2d<float> tiles, texture2d<half> zp, constant P& p, texture2d<float> body) {
  const float2 px = 1 / p.size; half c[6]; half cam = 0;
  const float2 o[6] = {float2(0, 0), float2(-4, -4), float2(4, -4), float2(4, 0), float2(-4, 4), float2(0, 4)};
  float4 t[5]; float any = 0;
  for (int i = 0; i < 5; i++) { t[i] = tiles.sample(n, in.uv + (i ? float2(i < 3 ? (i * 2 - 3) : 0, i < 3 ? 0 : (i * 2 - 7)) * 16 * px : float2(0))); any += t[i].w; }
  const float iz = zc.sample(n, in.uv).x, d = Back(p, iz);
  const bool near = iz * p.max_still >= 1;
  if (iz * kTraffic < 1 || (any == 0 && !near)) return 0;
  const float4 how = body.read(uint2(3, 0)); bool stiff = false; float2 one = 0;
  if (how.x > 0.8 && how.y > 200 && iz > how.z) {  // the player's car, one stiff body: told by distance alone
    float with = 0; for (int i = 0; i < 9; i++) with = max(with, tiles.sample(n, in.uv + float2(i % 3 - 1, i / 3 - 1) * 24 * px).w);
    const float4 rx = body.read(uint2(0, 0)), ry = body.read(uint2(1, 0)), rz = body.read(uint2(2, 0)); const float3 at = Place(p, in.uv, iz), to = Seen(p, float3(dot(rx.xyz, at) + rx.w, dot(ry.xyz, at) + ry.w, dot(rz.xyz, at) + rz.w));
    if (with > 1.5 && all(to.xy == saturate(to.xy))) {
      const float2 up = float2(0, 8 * px.y); const float slope = (zc.sample(n, in.uv + up).x - zc.sample(n, in.uv - up).x) / 16;  // flat ground: its shadow goes along with the car, see below
      const bool flat = t[0].z > 0 && slope > 0.00025 && slope < 0.0011;
      float world = Fit(p, zp, in.uv, d, iz, 0).x, stays = 1; for (int i = 0; i < 5; i++) stays = min(stays, abs(zp.sample(s, to.xy + (i ? float2(i < 3 ? i * 2 - 3 : 0, i < 3 ? 0 : i * 2 - 7) * 2 * px : float2(0))).x / to.z - 1));
      one = to.xy - in.uv;
      if (world > 0.012 || !flat) {  // a wheel that turns fits a little worse; where both fit, the world has to be clearly better
        const bool fits = stays < 0.04 && stays < world * 1.5 + 0.004;
        if (world < 0.012 && !fits) return 0;
        if (world > 0.012 && fits) return float4(one, -0.1, 1);
        stiff = true;  // both fit, or neither: the brightness decides below
      }
    }
  }
  float2 own = 0; float sum = 0;  // the movement of this tile and the four next to it, those with more drawing on them count more
  for (int i = 0; i < 5; i++) if (t[i].w > 1.5) { float k = t[i].w - 1.99; own += t[i].xy * k; sum += k; }
  if (sum > 0) own /= sum;
  float2 e2 = Fit(p, zp, in.uv, d, iz, own);
  bool ground = near && t[0].z > 0 && e2.x < 0.012 && e2.y < 0.03;  // as far away either way: fi_warp_fs looks closer
  if (ground) {  // and it lies flat, 0.7 to 3 m below the camera: 1/m grows evenly from top to bottom; the side of a car does not
    const float2 up = float2(0, 8 * px.y); const float slope = (zc.sample(n, in.uv + up).x - zc.sample(n, in.uv - up).x) / 16;
    ground = slope > 0.00025 && slope < 0.0011;
  }
  if (any == 0) return float4(0, 0, ground ? 1 : 0, 0);
  if (e2.x > 0.012 && e2.y > 0.03) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) e2.y = min(e2.y, abs(zp.sample(n, in.uv + own + float2(x, y) * 4 * px).x / iz - 1));  // an edge
  if (sum > 0 && e2.x > 0.012 && e2.y < 0.03) return float4(own, 0, 1);  // stays with the camera
  if (e2.x < 0.012 && e2.y > 0.03 && sum > 0) return 0;       // belongs to the world
  for (int i = 0; i < 6; i++) {
    float2 u = in.uv + o[i] * px;
    c[i] = cur.sample(s, u).x; cam += abs(c[i] - prev.sample(s, u + Cam(p, u, Back(p, zc.sample(n, u).x))).x);
  }
  half low = 1e3h; float2 best = 0;
  const int last = iz * p.max_still < 1 ? 5 : 6;  // standing still on the screen: only near
  for (int k = 0; k < last; k++) if (k == 5 || t[k].w > 0) {
    const float2 mv = k == 5 ? (stiff ? one : float2(0)) : t[k].xy;
    const float off = abs(zp.sample(n, in.uv + mv).x / iz - 1);  // the distance has to fit too; another car may come closer
    if (off > (k < 5 && t[k].w > 1.1 && t[k].w < 1.5 ? 2.2 * iz + 0.04 : 0.05)) continue;
    half e = 0;
    for (int i = 0; i < 6; i++) e += abs(c[i] - prev.sample(s, in.uv + o[i] * px + mv).x);
    if (e < low) low = e, best = mv;
  }
  if (low > 1e2h) return float4(0, 0, ground ? 1 : 0, 0);
  if (ground && length(best * p.size) >= 12) return float4(0, 0, 1, 0);
  if (ground) {  // the road under the car's shadow: as far away either way, so
    const float soft = smoothstep(0.4, 0.6, float((cam + 0.02h) / (cam + low + 0.04h)));  // how much of it stays with the car, not one or the other
    return float4(best * soft, 1, soft);
  }
  const float on = low + 0.01h < cam * 0.9h ? 1 : cam + 0.01h < low * 0.9h ? 0 : t[0].w > 0 ? 1 : 0;
  return float4(best * on, 0, on);  // weighted, so that it can be filtered
}
// Which movement holds here: a vote of the 3x3 points around, so that single ones do not tear holes and edges get smooth.
static float4 Vote(constant P& p, texture2d<float> still, float2 uv) {
  const float2 o = 2 / p.size;
  float4 k = 0.25 * (still.sample(s, uv - o) + still.sample(s, uv + o) + still.sample(s, uv + float2(o.x, -o.y)) + still.sample(s, uv + float2(-o.x, o.y)));
  return float4(k.w > 0 ? k.xy / k.w : float2(0), k.z, k.w);
}
// Half size: movement and distance of the nearest of each four points.
static float4 fi_half_at(V in, texture2d<half> hz, texture2d<float> still, constant P& p) {
  const float iz = hz.sample(n, in.uv).x; const float4 k = Vote(p, still, in.uv); const float soft = k.z > 0 ? 1 : k.z < -0.05 ? -1 : 0;  // the road under the car's shadow is near: fi_ground_fs has to look
  const float2 mv = k.w > 0.5 && iz * kTraffic > 1 ? k.xy : Cam(p, in.uv, Back(p, iz));
  return float4(mv, -iz, soft);  // -1/m: smaller is nearer, and exact far away too in 16 bits
}
// Each tile (16x16), from the half-size picture: the movement of its nearest and of its farthest point, how far away these are (-1/m), and in front.w
// whether the movement in it (up to the next tiles' first points) jumps anywhere. On a flat surface it grows evenly: no jump, however fast it goes by.
struct Tile { float4 front [[color(0)]]; float4 back [[color(1)]]; };
static Tile fi_tile_at(V in, texture2d<float> half_, constant P& p) {
  float4 lo = float4(0, 0, 2, 0), hi = float4(0, 0, -1e3, 0); float3 v[25]; const float2 px = 1 / p.size;
#pragma unroll
  for (int i = 0; i < 25; i++) {
    const float4 h = half_.sample(n, in.uv + (float2(i % 5, i / 5) * (16.0 / (5 - 1)) - 7) * px);
    v[i] = float3(h.xy * p.size, h.z);
    if (i % 5 < 5 - 1 && i / 5 < 5 - 1) { if (h.z < lo.z) lo = h; if (h.z > hi.z) hi = h; }
  }
  float jump = 0;
#pragma unroll
  for (int y = 0; y < 5; y++)
#pragma unroll
    for (int x = 1; x < 5 - 1; x++) {
      const float2 r = abs(v[y * 5 + x - 1].xy - 2 * v[y * 5 + x].xy + v[y * 5 + x + 1].xy), c = abs(v[(x - 1) * 5 + y].xy - 2 * v[x * 5 + y].xy + v[(x + 1) * 5 + y].xy);
      jump = max(jump, max(max(r.x, r.y), max(c.x, c.y)));
    }
  Tile o; o.front = float4(lo.xyz, jump > 2.0 ? 1 : 0); o.back = float4(hi.xyz, 0); return o;
}
// xy: the nearest foreground whose movement leads into this tile, zw: the farthest background around it; x = 9: simple, nothing covers or uncovers
// anything here (no jump in the tiles whose picture arrives here, and they are the ones this tile's own movement points back to).
static float4 fi_reach_at(V in, texture2d<float> front, texture2d<float> back, constant P& p) {
  const float4 own = front.sample(n, in.uv), behind = back.sample(n, in.uv); float nearest = own.z, farthest = behind.z; float2 fg = own.xy, bg = behind.xy;
  const float2 t = 16 / p.size, from = own.xy * 0.5 / t; bool simple = own.w == 0; int came = 0;
#pragma unroll
  for (int i = 0; i < 9; i++) {
    const float2 u = in.uv + float2(i % 3 - 1, i / 3 - 1) * t; if (any(u != saturate(u))) continue;
    const float4 b = back.sample(n, u); if (b.z > farthest) farthest = b.z, bg = b.xy;
  }
  for (int y = -3; y <= 3; y++) for (int x = -8; x <= 8; x++) {  // up to 256 pixels a frame sideways, 96 up and down
    const float2 u = in.uv + float2(x, y) * t; const float4 c = front.sample(n, u);
    const float2 land = abs(u + c.xy * 0.5 - in.uv) / t;  // where that tile is half way
    if (max(land.x, land.y) < 1.5 && all(u == saturate(u))) {
      if (max(land.x, land.y) < 1.1 && c.z < nearest) nearest = c.z, fg = c.xy;
      const float2 off = abs(float2(x, y) + from); came++;
      simple = simple && c.w == 0 && max(off.x, off.y) < 2.0;
    }
  }
  return float4(simple && came > 0 ? float2(9) : fg, bg);
}
// Flat ground near the car, point by point, in a draw of its own (in fi_warp_fs it cost 0.15 ms by its mere presence). Road: the two pictures along the road's movement; car: the same along the car's. Where the two of a pair
// are alike, that is the answer. Where neither pair is alike, light is just coming out from under the shadow or going into it: the point of the road
// is lit if one picture shows it lit, unless this place is dark in both, as in the car's shadow.
static half3 Ground(constant P& p, texture2d<half> z, texture2d<half> cur, texture2d<half> prev, texture2d<half> zp, float2 q, float2 own, half shade, half3 made) {
  const half3 l(0.25h, 0.5h, 0.25h);
  const float dq = Back(p, z.sample(s, q).x); const float2 road = Cam(p, q, dq), at = q - road * 0.5, then = q + road * 0.5;
  const bool ina = all(at == saturate(at)); if (!ina && any(then != saturate(then))) return made;
  half3 ra = cur.sample(s, at).rgb, rb = prev.sample(s, then).rgb; const half3 sa = cur.sample(s, q - own * 0.5).rgb, sb = prev.sample(s, q + own * 0.5).rgb;
  // only one of the two shows this point of the road: the other one was out of the picture, or something stood in front of it
  const float2 u = ina ? at : q; const float d = ina ? Back(p, z.sample(s, at).x) : dq;
  const bool bad_b = any(then != saturate(then)) || (ina && Fit(p, zp, u, d, Near(p, d), 0).x > 0.03), one = !ina || bad_b;
  if (!ina) ra = rb; else if (bad_b) rb = ra;
  const half3 dr = abs(ra - rb), ds = abs(sa - sb); const half er = one ? 0.12h : max(dr.x, max(dr.y, dr.z)), es = max(ds.x, max(ds.y, ds.z));
  const half hard = 0.2h - 0.3h * shade;  // `shade`: what the points around say; it counts where the pictures do not settle it
  const half car = smoothstep(0.35h + hard, 0.65h + hard, (er + 0.02h) / (er + es + 0.04h));
  const half3 either = mix(ra + rb, sa + sb, car) * 0.5h;
  const half la = dot(ra, l), lb = dot(rb, l), lc = dot(sa, l), ld = dot(sb, l), lo = min(min(la, lb), min(lc, ld));
  const half lit = smoothstep(0.3h, 0.7h, (max(lc, ld) - lo) / max(max(la, lb) - lo, 0.02h));
  return mix(either, mix(lc < ld ? sa : sb, la > lb ? ra : rb, lit), smoothstep(0.10h, 0.22h, min(er, es)));
}
// The made picture straight into what is shown, two draws: the tiles where all move alike (most; a small program: every pixel of a draw pays for the
// registers of the largest path), then the others. `real` is the finished picture: where it differs from the one before the HUD, the HUD is taken from it.
// The difficult tiles are marked in the depth of the pass (0.5; cleared to 1), then each program runs once over the whole picture, where the mark lets it.
struct M { float4 pos [[position]]; };
vertex M fi_mark_vs(uint i [[vertex_id]], uint k [[instance_id]], texture2d<float> reach [[texture(1)]]) {
  const uint2 size(reach.get_width(), reach.get_height()), at(k % size.x, k / size.x); const float2 uv = (float2(at) + float2(i & 1, i >> 1)) / float2(size);
  M o; o.pos = reach.read(at).x > 8 ? float4(-2, -2, 0, 1) : float4(uv * float2(2, -2) + float2(-1, 1), 0.5, 1); return o;
}
vertex V fi_at_vs(uint i [[vertex_id]], constant float& z [[buffer(1)]]) {
  V o; o.uv = float2((i << 1) & 2, i & 2); o.pos = float4(o.uv * float2(2, -2) + float2(-1, 1), z, 1); return o;
}
static half Most(half3 v) { return max(v.x, max(v.y, v.z)); }
static half4 Between(float2 q, float2 mv, float ground, bool found, texture2d<half> cur, texture2d<half> prev) {
  const float2 uc = q - mv * 0.5, up = q + mv * 0.5;
  const half3 a = cur.sample(s, uc).rgb, b = prev.sample(s, up).rgb; const half e = Most(abs(a - b));
  half w = 0.5h * (1.0h - smoothstep(0.08h, 0.30h, e));
  if (ground < 0) w = 0.5h * (1.0h - smoothstep(0.02h, 0.08h, e));  // the car itself: what differs there turns (a wheel) or is a reflection: one of them, not both
  if (!found) w = max(w, half(smoothstep(0.04h, 0.16h, e)));
  if (any(up != saturate(up))) w = 0;
  if (any(uc != saturate(uc))) w = 1;
  return half4(mix(a, b, w), ground > 0 && e > 0.03h ? 0 : 1);  // 0: fi_ground_fs looks at it again
}
fragment half4 fi_plain_fs(V in [[stage_in]], texture2d<half> cur [[texture(1)]], texture2d<half> prev [[texture(2)]],
                           texture2d<float> half_ [[texture(5)]], texture2d<half> real [[texture(7)]], constant P& p [[buffer(0)]]) {
  const uint2 at = uint2(in.pos.xy); const half3 r = real.read(at).rgb;
  if (Most(abs(r - cur.read(at).rgb)) > 0.008h) return half4(r, 1);
  const float2 q = in.pos.xy / p.size; const float4 here = half_.sample(n, q);
  const float4 then = half_.sample(n, q - half_.sample(n, q - here.xy * 0.5).xy * 0.5);
  return Between(q, then.xy, max(here.w, then.w), true, cur, prev);
}
fragment half4 fi_full_fs(V in [[stage_in]], texture2d<half> z [[texture(0)]], texture2d<half> cur [[texture(1)]], texture2d<half> prev [[texture(2)]], texture2d<float> reach [[texture(4)]],
                          texture2d<float> half_ [[texture(5)]], texture2d<half> zp [[texture(6)]], texture2d<half> real [[texture(7)]], constant P& p [[buffer(0)]]) {
  const uint2 at = uint2(in.pos.xy); const half3 full = real.read(at).rgb;
  if (Most(abs(full - cur.read(at).rgb)) > 0.008h) return half4(full, 1);
  const float2 q = in.pos.xy / p.size; const float4 r = reach.sample(n, q), here = half_.sample(n, q);
  // three beginnings: the movement found here, what is behind, the foreground that may arrive; all three at once (one after the other takes longer)
  const float2 c[3] = {here.xy, r.zw, r.xy}; float2 m[3]; float4 g[3];
#pragma unroll
  for (int i = 0; i < 3; i++) m[i] = half_.sample(n, q - c[i] * 0.5).xy;
#pragma unroll
  for (int i = 0; i < 3; i++) g[i] = half_.sample(n, q - m[i] * 0.5);
  float2 best = here.xy, close = 0; float nearest = 2, least = 36, ground = here.w; bool found = false, almost = false;
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const float2 miss = (g[i].xy - m[i]) * p.size; const float off = dot(miss, miss);
    const bool hit = off < 2.0 && g[i].z < nearest, nearer = off < least;
    nearest = hit ? g[i].z : nearest; best = hit ? g[i].xy : best; ground = hit ? max(here.w, g[i].w) : ground; found = found || hit;
    least = nearer ? off : least; close = nearer ? g[i].xy : close; almost = almost || nearer;
  }
  if (!found && almost) best = close, found = true;  // neighbours differ by a few pixels: nothing is covered here
  if (!found) {  // covered in the newer picture: only the older one shows what is behind
    best = r.zw; const float2 up = q + best * 0.5; const float was = zp.sample(n, up).x;
    if (p.edges > 0 && max(z.sample(n, q - best * 0.5).x, z.sample(n, q).x) < 0.9 * was) {  // unless something of the world stood in front there, in that one, and has moved on (the newer one shows where to): then the newer
      const float4 h = p.m * float4(up.x * 2 - 1, 1 - up.y * 2, Back(p, was), 1); const float is = was * h.w; const float2 to = up - Cam(p, up, Back(p, is));
      found = abs(z.sample(n, to).x - is) < 0.06 * is;
    }
  }
  return Between(q, best, ground, found, cur, prev);
}
// One square for each tile around the player's car (told by fi_agree_fs), nothing for the others.
vertex V fi_tiles_vs(uint i [[vertex_id]], uint k [[instance_id]], texture2d<float> tiles [[texture(0)]], constant P& p [[buffer(0)]]) {
  const uint2 at(k % tiles.get_width(), k / tiles.get_width());
  V o; o.uv = (float2(at) + float2(i & 1, i >> 1)) * 16 / p.size;
  o.pos = tiles.read(at).z > 0 ? float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1) : float4(-2, -2, 0, 1);
  return o;
}
fragment half4 fi_ground_fs(V in [[stage_in]], half4 made [[color(0)]], texture2d<half> z [[texture(0)]], texture2d<half> cur [[texture(1)]], texture2d<half> prev [[texture(2)]],
                            texture2d<float> still [[texture(3)]], texture2d<half> zp [[texture(6)]], constant P& p [[buffer(0)]]) {
  if (made.a > 0.5h) return made;
  const float2 q = in.pos.xy / p.size; const float4 k = Vote(p, still, q);
  return half4(Ground(p, z, cur, prev, zp, q, k.xy, half(k.w), made.rgb), 1);
}
// The picture's edge: what has left the newer picture is nowhere in its movements, so half way it went missing too early, or stood torn beside what is
// behind it. The older picture still shows it, with its distance. One square for each tile that something 2.5 m away would have left by now.
vertex V fi_edge_vs(uint i [[vertex_id]], uint k [[instance_id]], texture2d<float> reach [[texture(1)]], constant P& p [[buffer(0)]]) {
  const uint2 size(reach.get_width(), reach.get_height()), at(k % size.x, k / size.x); const float2 t = 16 / p.size, mid = (float2(at) + 0.5) * t;
  const float2 gone = abs(mid - Cam(p, mid, Back(p, 0.4)) * 0.5 - 0.5) + t * 0.5;
  V o; o.uv = (float2(at) + float2(i & 1, i >> 1)) * t;
  o.pos = max(gone.x, gone.y) > 0.5 ? float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1) : float4(-2, -2, 0, 1); return o;
}
fragment half4 fi_edge_fs(V in [[stage_in]], half4 made [[color(0)]], texture2d<half> z [[texture(0)]], texture2d<half> cur [[texture(1)]], texture2d<half> prev [[texture(2)]],
                          texture2d<half> zp [[texture(6)]], texture2d<half> real [[texture(7)]], constant P& p [[buffer(0)]]) {
  const uint2 at = uint2(in.pos.xy); if (Most(abs(real.read(at).rgb - cur.read(at).rgb)) > 0.008h) return made;
  const float2 q = in.pos.xy / p.size, far = Cam(p, q, Back(p, 0.5)) * 0.5; float2 best = 0; float nearest = 0; bool gone = false;
#pragma unroll
  for (int i = 0; i < 12; i++) {  // along the way from here to where something 2 m away was: what stood there, and where is it half way?
    float2 u = q + far * ((i + 0.5) / 12); float was = zp.sample(n, u).x; if (was <= nearest || any(u != saturate(u))) continue;
    float2 mv = 0;
    for (int k = 0; k < 2; k++) { const float2 now = u - mv; const float4 h = p.m * float4(now.x * 2 - 1, 1 - now.y * 2, Back(p, was), 1);  // (its distance now: was * h.w)
      mv = Cam(p, now, Back(p, was * h.w)); }
    const float2 miss = abs(q + mv * 0.5 - u) * p.size; if (max(miss.x, miss.y) > 10) continue;  // it is somewhere else half way
    u = q + mv * 0.5; const float there = zp.sample(n, u).x; if (abs(there - was) > 0.08 * was || any(u != saturate(u))) continue;
    nearest = was; best = u; gone = any(u - mv != saturate(u - mv));
  }
  if (!gone || abs(z.sample(n, best).x - nearest) < 0.12 * nearest) return made;  // still in the newer picture; or as far away there now: a wall, the road, a car alongside
  return half4(prev.sample(s, best).rgb, 1);
}
fragment float4 fi_search_fs(V in [[stage_in]], texture2d<half> zc [[texture(0)]], texture2d<half> cur [[texture(1)]], texture2d<half> prev [[texture(2)]], texture2d<float> before [[texture(3)]], texture2d<half> zp [[texture(4)]], constant P& p [[buffer(0)]]) { return fi_search_at(in, zc, cur, prev, before, zp, p); }
kernel void fi_search_cs(uint2 at [[thread_position_in_grid]], texture2d<half> zc [[texture(0)]], texture2d<half> cur [[texture(1)]], texture2d<half> prev [[texture(2)]], texture2d<float> before [[texture(3)]], texture2d<half> zp [[texture(4)]], constant P& p [[buffer(0)]], texture2d<float, access::write> out [[texture(8)]]) {
  V in; in.pos = 0; in.uv = (float2(at) + 0.5) / float2(out.get_width(), out.get_height()); out.write(fi_search_at(in, zc, cur, prev, before, zp, p), at);
}
fragment float4 fi_agree_fs(V in [[stage_in]], texture2d<float> tiles [[texture(0)]], constant P& p [[buffer(0)]]) { return fi_agree_at(in, tiles, p); }
kernel void fi_agree_cs(uint2 at [[thread_position_in_grid]], texture2d<float> tiles [[texture(0)]], constant P& p [[buffer(0)]], texture2d<float, access::write> out [[texture(8)]]) {
  V in; in.pos = 0; in.uv = (float2(at) + 0.5) / float2(out.get_width(), out.get_height()); out.write(fi_agree_at(in, tiles, p), at);
}
fragment float4 fi_object_fs(V in [[stage_in]], texture2d<half> zc [[texture(0)]], texture2d<half> cur [[texture(1)]], texture2d<half> prev [[texture(2)]], texture2d<float> tiles [[texture(3)]], texture2d<half> zp [[texture(4)]], texture2d<float> body [[texture(5)]], constant P& p [[buffer(0)]]) { return fi_object_at(in, zc, cur, prev, tiles, zp, p, body); }
kernel void fi_object_cs(uint2 at [[thread_position_in_grid]], texture2d<half> zc [[texture(0)]], texture2d<half> cur [[texture(1)]], texture2d<half> prev [[texture(2)]], texture2d<float> tiles [[texture(3)]], texture2d<half> zp [[texture(4)]], texture2d<float> body [[texture(5)]], constant P& p [[buffer(0)]], texture2d<float, access::write> out [[texture(8)]]) {
  V in; in.pos = 0; in.uv = (float2(at) + 0.5) / float2(out.get_width(), out.get_height()); out.write(fi_object_at(in, zc, cur, prev, tiles, zp, p, body), at);
}
fragment float4 fi_half_fs(V in [[stage_in]], texture2d<half> hz [[texture(0)]], texture2d<float> still [[texture(1)]], constant P& p [[buffer(0)]]) { return fi_half_at(in, hz, still, p); }
kernel void fi_half_cs(uint2 at [[thread_position_in_grid]], texture2d<half> hz [[texture(0)]], texture2d<float> still [[texture(1)]], constant P& p [[buffer(0)]], texture2d<float, access::write> out [[texture(8)]]) {
  V in; in.pos = 0; in.uv = (float2(at) + 0.5) / float2(out.get_width(), out.get_height()); out.write(fi_half_at(in, hz, still, p), at);
}
fragment Tile fi_tile_fs(V in [[stage_in]], texture2d<float> half_ [[texture(0)]], constant P& p [[buffer(0)]]) { return fi_tile_at(in, half_, p); }
kernel void fi_tile_cs(uint2 at [[thread_position_in_grid]], texture2d<float> half_ [[texture(0)]], constant P& p [[buffer(0)]], texture2d<float, access::write> out [[texture(8)]], texture2d<float, access::write> out2 [[texture(9)]]) {
  V in; in.pos = 0; in.uv = (float2(at) + 0.5) / float2(out.get_width(), out.get_height()); const Tile r = fi_tile_at(in, half_, p); out.write(r.front, at); out2.write(r.back, at);
}
fragment float4 fi_reach_fs(V in [[stage_in]], texture2d<float> front [[texture(0)]], texture2d<float> back [[texture(1)]], constant P& p [[buffer(0)]]) { return fi_reach_at(in, front, back, p); }
kernel void fi_reach_cs(uint2 at [[thread_position_in_grid]], texture2d<float> front [[texture(0)]], texture2d<float> back [[texture(1)]], constant P& p [[buffer(0)]], texture2d<float, access::write> out [[texture(8)]]) {
  V in; in.pos = 0; in.uv = (float2(at) + 0.5) / float2(out.get_width(), out.get_height()); out.write(fi_reach_at(in, front, back, p), at);
}
// ---- Ninth version: the same results in fewer waits. fi_begin_cs does the first step and the easy tiles of the search (its points are the 1/4 points
// themselves: one thread each, 32 of them two tiles); the expensive tiles go on two lists: fi_attached_cs, fi_traffic_cs run over them only, side by side.
// fi_tilez_cs takes its 25 points from where fi_half_cs takes them, so the two run side by side too.
struct Work { uint groups, one, two; atomic_uint count; };  // the arguments of the list's indirect dispatch: groups of 32; how many tiles
static void Add(device Work& w, device ushort2* list, uint2 at) {
  const uint k = atomic_fetch_add_explicit(&w.count, 1, memory_order_relaxed); list[k] = ushort2(at);
  if (k % 32 == 0) atomic_fetch_add_explicit((device atomic_uint*)&w.groups, 1, memory_order_relaxed);
}
kernel void fi_begin_cs(uint2 at [[thread_position_in_grid]], uint2 in [[thread_position_in_threadgroup]],
                        texture2d<half> cur [[texture(0)]], depth2d<float> depth [[texture(1)]], texture2d<half> prev [[texture(2)]], texture2d<float> before [[texture(3)]], texture2d<half> zp [[texture(4)]],
                        constant P& p [[buffer(0)]], device Work* work [[buffer(1)]], device ushort2* attached [[buffer(2)]], device ushort2* traffic [[buffer(3)]],
                        texture2d<half, access::write> luma [[texture(8)]], texture2d<half, access::write> z [[texture(9)]], texture2d<half, access::write> hz [[texture(10)]], texture2d<float, access::write> out [[texture(11)]]) {
  // the 4x4 block of the picture (fi_luma_cs)
  const half3 l(0.25h, 0.5h, 0.25h); const float2 o = 1 / p.size; const uint2 block = min(at, uint2(luma.get_width(), luma.get_height()) - 1); const float2 uv = (float2(block) + 0.5) * 4 * o; half v = 0; float4 g[4];
#pragma unroll
  for (int i = 0; i < 4; i++) { const float2 u = uv + float2(i % 2 * 2 - 1, i / 2 * 2 - 1) * o; v += dot(cur.sample(s, u).rgb, l); g[i] = depth.gather(n, u); }
  half4 four;
#pragma unroll
  for (uint i = 0; i < 4; i++) { const float2 a = p.reversed ? max(g[i].xy, g[i].zw) : min(g[i].xy, g[i].zw); four[i] = half(Near(p, p.reversed ? max(a.x, a.y) : min(a.x, a.y))); }
  const half dist = half(Near(p, g[3].w)), c = rint(saturate(v * 0.25h) * 255) / 255;
  if (all(block == at)) {
#pragma unroll
    for (uint i = 0; i < 4; i++) hz.write(half4(four[i]), at * 2 + uint2(i % 2, i / 2));
    luma.write(half4(v * 0.25h), at); z.write(half4(dist), at);
  }
  // the tile (fi_search_at): this block's middle is one of its 16 points, 12 of them count
  const bool right = in.x >= 4; const uint2 k = in & 3; const bool counts = k.x != ((k.y & 1) ? 1u : 2u);
  const uint2 tile = at / 4; const float2 u = (float2(at) + 0.5) * 4 * o; const float iz = dist, d = Back(p, iz);
#define BOTH(op, x, none) (right ? op(right ? (x) : (none)) : op(right ? (none) : (x)))
  const float2 lohi = float2(counts ? iz : 0, counts && iz * p.max_still >= 1 ? 1 : 0);
  const float topl = simd_max(right ? 0 : lohi.x), topr = simd_max(right ? lohi.x : 0), top = right ? topr : topl;
  const float4 old = before.sample(n, (float2(tile) + 0.5) * 16 * o); const float2 was = old.w > 0 ? old.xy : float2(0);
  float4 q = p.m * float4(u.x * 2 - 1, 1 - u.y * 2, d, 1); const float2 then = float2(q.x / q.w * 0.5 + 0.5, 0.5 - q.y / q.w * 0.5);
  const float world = abs(zp.sample(s, then).x * q.w / iz - 1), stays = abs(zp.sample(n, u + was).x / iz - 1);
  const float fits = counts && iz * p.max_still >= 1 && world > 0.012 && stays < 0.03 ? 1 : 0;
  const float cam = counts ? abs(c - prev.sample(s, then).x) : 0, none = counts ? abs(c - prev.sample(s, u).x) : 0;
  const float4 mine(lohi.y, fits, cam, none), suml = simd_sum(right ? float4(0) : mine), sumr = simd_sum(right ? mine : float4(0)), sum = right ? sumr : suml;
  if (any(k != 0) || any(tile >= uint2(out.get_width(), out.get_height()))) return;
  float4 r = 0; const float m = 1 / max(top, 1e-6);
  if (top * kTraffic >= 1) {
    if (sum.x >= 8 && sum.y >= 8) return Add(work[0], attached, tile);
    if (m > p.max_still ? sum.z >= 0.12 : sum.z >= 0.10) return Add(work[1], traffic, tile);
    if (m <= p.max_still) r.z = sum.w < sum.z + 0.02 ? 1 : 0;
  }
  out.write(r, tile);
}
kernel void fi_attached_cs(uint i [[thread_position_in_grid]], texture2d<half> zc [[texture(0)]], texture2d<half> cur [[texture(1)]], texture2d<half> prev [[texture(2)]], texture2d<float> before [[texture(3)]], texture2d<half> zp [[texture(4)]],
                           constant P& p [[buffer(0)]], device const uint4* work [[buffer(1)]], device const ushort2* list [[buffer(2)]], texture2d<float, access::write> out [[texture(8)]]) {
  if (i >= work[0].w) return;
  const uint2 at = uint2(ushort2(list[i])); const float2 uv = (float2(at) + 0.5) / float2(out.get_width(), out.get_height()), px = 1 / p.size; float ds[12];
#pragma unroll
  for (int k = 0; k < 12; k++) ds[k] = Back(p, zc.sample(n, uv + kPts[k] * px).x);
  out.write(Attached(uv, ds, cur, prev, before, zp, p), at);
}
kernel void fi_traffic_cs(uint i [[thread_position_in_grid]], texture2d<half> zc [[texture(0)]], texture2d<half> cur [[texture(1)]], texture2d<half> prev [[texture(2)]], texture2d<float> before [[texture(3)]], texture2d<half> zp [[texture(4)]],
                          constant P& p [[buffer(0)]], device const uint4* work [[buffer(1)]], device const ushort2* list [[buffer(3)]], texture2d<float, access::write> out [[texture(8)]]) {
  if (i >= work[1].w) return;
  const uint2 at = uint2(ushort2(list[i])); V in; in.pos = 0; in.uv = (float2(at) + 0.5) / float2(out.get_width(), out.get_height()); out.write(fi_search_at(in, zc, cur, prev, before, zp, p, false), at);
}
static Tile Corners(thread const float4 (&h)[25], constant P& p) {
  float4 lo = float4(0, 0, 2, 0), hi = float4(0, 0, -1e3, 0); float jump = 0;
#pragma unroll
  for (int i = 0; i < 25; i++) if (i % 5 < 4 && i / 5 < 4) { if (h[i].z < lo.z) lo = h[i]; if (h[i].z > hi.z) hi = h[i]; }
#pragma unroll
  for (int y = 0; y < 5; y++)
#pragma unroll
    for (int x = 1; x < 4; x++) {
      const float2 r = abs(h[y * 5 + x - 1].xy - 2 * h[y * 5 + x].xy + h[y * 5 + x + 1].xy) * p.size, c = abs(h[(x - 1) * 5 + y].xy - 2 * h[x * 5 + y].xy + h[(x + 1) * 5 + y].xy) * p.size;
      jump = max(jump, max(max(r.x, r.y), max(c.x, c.y)));
    }
  Tile o; o.front = float4(lo.xyz, jump > 2.0 ? 1 : 0); o.back = float4(hi.xyz, 0); return o;
}
kernel void fi_tilez_cs(uint2 at [[thread_position_in_grid]], texture2d<half> hz [[texture(0)]], texture2d<float> still [[texture(1)]], constant P& p [[buffer(0)]],
                        texture2d<float, access::write> out [[texture(8)]], texture2d<float, access::write> out2 [[texture(9)]]) {
  const float2 size(hz.get_width(), hz.get_height()); float4 h[25];
#pragma unroll
  for (int i = 0; i < 25; i++) { V in; in.pos = 0; in.uv = (min(float2(at * 8 + uint2(i % 5, i / 5) * 2), size - 1) + 0.5) / size; h[i] = float4(half4(fi_half_at(in, hz, still, p))); }
  const Tile r = Corners(h, p); out.write(r.front, at); out2.write(r.back, at);
}
// ... and the lists start empty again: the last step's first thread, after both have been used.
kernel void fi_reachn_cs(uint2 at [[thread_position_in_grid]], texture2d<float> front [[texture(0)]], texture2d<float> back [[texture(1)]], constant P& p [[buffer(0)]], device uint4* work [[buffer(1)]], texture2d<float, access::write> out [[texture(8)]]) {
  V in; in.pos = 0; in.uv = (float2(at) + 0.5) / float2(out.get_width(), out.get_height()); out.write(fi_reach_at(in, front, back, p), at);
  if (all(at == 0)) work[0] = work[1] = uint4(0, 1, 1, 0);
}
// To see what a wait between two steps costs: nothing but one point written.
kernel void fi_nothing_cs(uint2 at [[thread_position_in_grid]], texture2d<float> before [[texture(0)]], texture2d<float, access::write> out [[texture(8)]]) { out.write(before.read(at) + 1, at); }
// fi_half_cs and fi_tile_cs in one: a group of 8x8 threads is one tile; every second point is one of the tile's 5x5, the nine beyond its edge come extra.
kernel void fi_halftile_cs(uint2 at [[thread_position_in_grid]], uint2 in [[thread_position_in_threadgroup]], uint2 tile [[threadgroup_position_in_grid]], uint li [[thread_index_in_threadgroup]],
                           texture2d<half> hz [[texture(0)]], texture2d<float> still [[texture(1)]], constant P& p [[buffer(0)]], threadgroup half4* h [[threadgroup(0)]],
                           texture2d<float, access::write> out [[texture(8)]], texture2d<float, access::write> front [[texture(9)]], texture2d<float, access::write> back [[texture(10)]]) {
  const uint2 last(hz.get_width() - 1, hz.get_height() - 1); const float2 size = float2(last + 1); V v; v.pos = 0;
  v.uv = (float2(min(at, last)) + 0.5) / size; const float4 r = fi_half_at(v, hz, still, p);
  if (all(at <= last)) out.write(r, at);
  if (all((in & 1) == 0)) h[in.y / 2 * 5 + in.x / 2] = half4(r);
  if (li < 9) { const uint2 k = li < 5 ? uint2(4, li) : uint2(li - 5, 4); v.uv = (float2(min(tile * 8 + k * 2, last)) + 0.5) / size; h[k.y * 5 + k.x] = half4(fi_half_at(v, hz, still, p)); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (li == 0) { float4 g[25]; for (int i = 0; i < 25; i++) g[i] = float4(h[i]); const Tile o = Corners(g, p); front.write(o.front, tile); back.write(o.back, tile); }
}
)MSL";
