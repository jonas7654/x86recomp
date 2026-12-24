#pragma once
// Frame generation (RECOMP_FI=1, or N >= 30: by turns of N frames off and on; RECOMP_FI_MARK=1: a square in the corner, green on,
// red off; RECOMP_FI_GUARD=0: never off when the chip is hot). Off without the switch. Between two frames of the game one made from them (frame_generation_msl.h) is
// shown: the made one first, the real one a refresh later. Where the finished picture differs from the scene before the HUD, the made one takes the
// finished one: the HUD stays sharp. Shown by a thread of its own (FiShow) once the GPU is done with the frame, so that the renderer never waits for
// the display; it draws the made picture straight into the drawable.
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#include <pthread.h>
#include <unistd.h>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include "runtime/gfx/gpu_timer.h"
#include "runtime/gfx/rcas.h"
#include "runtime/gfx/frame_generation_msl.h"

namespace recomp::gfx {

inline constexpr char kFiShowShader[] = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; float2 uv; };
struct S { int same, mark; };
vertex V fi_vs(uint i [[vertex_id]]) {
  V o; o.uv = float2((i << 1) & 2, i & 2);
  o.pos = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
  return o;
}
fragment half4 fi_show_fs(V in [[stage_in]], texture2d<half> real [[texture(0)]], constant S& c [[buffer(0)]]) {
  constexpr sampler s(filter::linear, address::clamp_to_edge); const uint2 at = uint2(in.pos.xy);
  if (c.mark && at.x >= 40 && at.x < 72 && at.y >= 40 && at.y < 72) return c.mark > 1 ? half4(0, 0.8h, 0, 1) : half4(0.8h, 0, 0, 1);
  return half4(c.same ? real.read(at).rgb : real.sample(s, in.uv).rgb, 1);
}
fragment half4 fi_square_fs(V in [[stage_in]]) { return half4(0, 0.8h, 0, 1); }
)MSL";

// taa_fs (metal_device.mm) with the distances besides (1/m): the nearest of each four points (half size), and one point of each 4x4 (a quarter).
inline constexpr char kFiTaaShader[] = R"MSL(
fragment TaaTargets fi_taa_fs(TriOut in [[stage_in]], texture2d<half, access::read> color [[texture(0)]], depth2d<float, access::read> depth [[texture(1)]],
                              texture2d<half> history [[texture(2)]], texture2d<half, access::write> hz [[texture(3)]], texture2d<half, access::write> z [[texture(4)]],
                              constant TaaParams& p [[buffer(0)]], constant float2& planes [[buffer(1)]]) {
  const uint2 at = uint2(in.pos.xy); const float d = depth.read(at), far = p.reversed ? 1 - d : d;
  const float iz = (1 - far * (planes.y - planes.x) / planes.y) / planes.x, top = quad_max(iz);
  if (all((at & 1) == 0)) hz.write(half4(half(top)), at / 2);
  if (all((at & 3) == 2)) z.write(half4(half(iz)), at / 4);
  const half4 o = taa_resolve(color, depth, history, p, at, uint2(color.get_width(), color.get_height()));
  return {o, o};
}
#ifdef FI_LEAN
fragment TaaTargets fi_taa_lean_fs(TriOut in [[stage_in]], texture2d<half> color [[texture(0)]], depth2d<float> depth [[texture(1)]],
                              texture2d<half> history [[texture(2)]], texture2d<half, access::write> hz [[texture(3)]], texture2d<half, access::write> z [[texture(4)]],
                              constant TaaParams& p [[buffer(0)]], constant float2& planes [[buffer(1)]]) {
  const uint2 at = uint2(in.pos.xy); const float d = depth.sample(kTaaPoint, in.pos.xy * p.inv_size), far = p.reversed ? 1 - d : d;
  const float iz = (1 - far * (planes.y - planes.x) / planes.y) / planes.x, top = quad_max(iz);
  if (all((at & 1) == 0)) hz.write(half4(half(top)), at / 2);
  if (all((at & 3) == 2)) z.write(half4(half(iz)), at / 4);
  const half4 o = taa_resolve_lean(color, depth, history, p, in.pos.xy);
  return {o, o};
}
#endif
)MSL";

inline void FiWriteJpeg(const uint8_t* bgra, NSUInteger w, NSUInteger h, NSString* path) {
  CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
  CGDataProviderRef dp = CGDataProviderCreateWithData(nullptr, bgra, w * h * 4, nullptr);
  CGImageRef img = CGImageCreate(w, h, 8, 32, w * 4, cs, kCGImageAlphaNoneSkipFirst | kCGBitmapByteOrder32Little, dp, nullptr, false, kCGRenderingIntentDefault);
  CGImageDestinationRef to = CGImageDestinationCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:path], CFSTR("public.jpeg"), 1, nullptr);
  if (to) {
    CGImageDestinationAddImage(to, img, (__bridge CFDictionaryRef) @{(__bridge NSString*)kCGImageDestinationLossyCompressionQuality : @0.95});
    CGImageDestinationFinalize(to);
    CFRelease(to);
  }
  CGImageRelease(img);
  CGDataProviderRelease(dp);
  CGColorSpaceRelease(cs);
}

// Is there time for the generation? Off when the graphics chip is busy for almost the whole frame (hot, at a low clock), on again when there would be
// room for it. After a short stay it waits longer, so that it does not flicker between the two.
class FiGuard {
 public:
  using Log = void (*)(const char*);
  void Start(Log log) {
    const char* e = std::getenv("RECOMP_FI_GUARD");
    never_ = e && !std::strcmp(e, "0");
    if (e) std::sscanf(e, "%lf,%lf,%lf", &off_at_, &on_at_, &share_);  // "31.5,29.5,1.10": other limits, for trials
    log_ = log;
  }
  bool Allowed() const { return never_ || on_.load(std::memory_order_relaxed); }
  // What showing the pictures takes of a frame (ms, a mean): the renderer's own times do not have it.
  double ShowMs() const { return show_ms_.load(std::memory_order_relaxed); }
  // For the size of the scene (dynamic_scale.h): the time a frame counts as, `ms` being the renderer's own. What showing takes is added. The generation
  // pauses at 31.5 ms a frame, the scene is to get smaller before that: so 1.8 ms more once the mean of a second comes near it (then a mean of 8 frames
  // over 31.0 is enough, not 32.8), a little more before. Paused all the same: as much as asks for the next smaller size at once; negative: nothing
  // smaller is left, the size stays as it is.
  double CountsAs(double ms, bool smallest) const {
    if (!Allowed()) return smallest ? -1 : 1e3;
    return ms + ShowMs() + (mean_now_.load(std::memory_order_relaxed) > off_at_ - 1 ? 1.8 : 0.6);
  }
  // Completion handlers: a command buffer's time on the chip, once for overlapping ones; `last`: the game's frame ends with it, made with the generation or not.
  void Ran(double start, double end, bool last, bool with) {
    std::lock_guard<std::mutex> l(mu_);
    if (end > start) {
      const double from = std::max(start, until_);
      until_ = std::max(until_, end);
      if (end > from) sum_ += (end - from) * 1e3, show_sum_ += last ? 0 : (end - from) * 1e3;
    }
    if (!last) return;
    const double was = show_ms_.load(std::memory_order_relaxed);
    show_ms_.store(was + (std::min(show_sum_, 20.0) - was) / 30, std::memory_order_relaxed);
    show_sum_ = 0;
    const double ms = sum_;
    sum_ = 0;
    if (ms <= 0 || ms > 200) return;
    mean_ = mean_ <= 0 ? ms : mean_ + (ms - mean_) / 30;
    mean_now_.store(mean_, std::memory_order_relaxed);
    over_ = over_ * (1 - 1.0 / 60) + (ms > kFrame ? 1 : 0);
    if (on_.load(std::memory_order_relaxed)) {
      if (!with || (mean_ < off_at_ && over_ < 8)) return;
      hold_ = end - since_ < 60 ? std::min(hold_ * 2, 160.0) : 5.0;
      Turn(false, end);
    } else if (end - since_ > hold_ && mean_ * share_ < on_at_) {
      Turn(true, end);
    }
  }

 private:
  static constexpr double kFrame = 1000.0 / 30;       // ms at 30 frames a second
  double off_at_ = 31.5, on_at_ = 29.5, share_ = 1.10;  // ms; the generation's share of a frame
  void Turn(bool on, double now) {
    char s[96];
    std::snprintf(s, sizeof s, "fw %d %.4f %.2f %.1f", on ? 1 : 0, now, mean_, hold_);
    if (!never_ && log_) log_(s), std::fprintf(stderr, "fi: %s at %.1f ms a frame\n", on ? "on again" : "off, no time left", mean_);
    on_.store(on, std::memory_order_relaxed);
    since_ = now, over_ = 0;
  }
  std::mutex mu_;
  std::atomic<bool> on_{true};
  std::atomic<double> show_ms_{0}, mean_now_{0};
  double show_sum_ = 0;
  bool never_ = false;
  Log log_ = nullptr;
  double until_ = 0, sum_ = 0, mean_ = 0, over_ = 0, since_ = 0, hold_ = 5;
};

struct FiParams { float m[16], size[2]; uint32_t rev, pad; float n, f, still, pad2; float open[2], pad3[2]; };
// What the made picture is drawn from.
struct FiMade {
  id<MTLTexture> z = nil, cur = nil, prev = nil, still = nil, reach = nil, half = nil, zp = nil, agree = nil;
  FiParams p;
};

// The thread that shows them.
class FiShow {
 public:
  struct Job {
    id<MTLTexture> real = nil;
    FiMade made;
    uint64_t serial = 0;
    double called = 0;
    int mark = 0, turn = 0;
    bool with = false, half_rate = false;
  };
  using Log = void (*)(const char*);
  FiGuard guard;

  bool Start(id<MTLDevice> dev, id<MTLLibrary> made, CAMetalLayer* layer, NSUInteger w, NSUInteger h, Log log) {
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kFiShowShader) options:nil error:&err];
    if (!lib) return std::fprintf(stderr, "fi: %s\n", err.localizedDescription.UTF8String), false;
    MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"fi_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"fi_show_fs"];
    pd.colorAttachments[0].pixelFormat = layer.pixelFormat;
    pipe_ = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!pipe_) return std::fprintf(stderr, "fi: %s\n", err.localizedDescription.UTF8String), false;
    auto pipe = [&](id<MTLLibrary> from, NSString* vs, NSString* fs) {
      MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
      d.vertexFunction = [from newFunctionWithName:vs];
      if (fs) d.fragmentFunction = [from newFunctionWithName:fs];
      d.colorAttachments[0].pixelFormat = layer.pixelFormat;
      if (!fs) d.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
      d.depthAttachmentPixelFormat = MTLPixelFormatDepth16Unorm;
      NSError* e2 = nil;
      id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e2];
      if (!p) std::fprintf(stderr, "fi: %s: %s\n", vs.UTF8String, e2.localizedDescription.UTF8String);
      return p;
    };
    mark_p_ = pipe(made, @"fi_mark_vs", nil), plain_p_ = pipe(made, @"fi_at_vs", @"fi_plain_fs"), full_p_ = pipe(made, @"fi_at_vs", @"fi_full_fs");
    ground_p_ = pipe(made, @"fi_tiles_vs", @"fi_ground_fs"), square_p_ = pipe(lib, @"fi_vs", @"fi_square_fs");
    if (!mark_p_ || !plain_p_ || !full_p_ || !ground_p_ || !square_p_) return false;
    if (const char* e = std::getenv("RECOMP_FI_EDGE"); e && (*e == '1' || *e == '2')) edge_p_ = pipe(made, @"fi_edge_vs", @"fi_edge_fs"), std::fprintf(stderr, "fi: edges out of the older picture %s\n", edge_p_ ? "on" : "not possible");
    auto state = [&](MTLCompareFunction c, bool write) {
      MTLDepthStencilDescriptor* d = [MTLDepthStencilDescriptor new];
      d.depthCompareFunction = c;
      d.depthWriteEnabled = write;
      return [dev newDepthStencilStateWithDescriptor:d];
    };
    write_ = state(MTLCompareFunctionAlways, true), nearer_ = state(MTLCompareFunctionLess, false), behind_ = state(MTLCompareFunctionGreater, false), any_ = state(MTLCompareFunctionAlways, false);
    MTLTextureDescriptor* md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth16Unorm width:w height:h mipmapped:NO];
    md.storageMode = MTLStorageModeMemoryless;  // never leaves the chip
    md.usage = MTLTextureUsageRenderTarget;
    mask_ = [dev newTextureWithDescriptor:md];
    queue_ = [dev newCommandQueue];
    layer_ = layer;
    guard.Start(log);
    if (const char* s = std::getenv("RECOMP_FI_SAVE")) save_ = std::atoi(s);
    if (const char* s = std::getenv("RECOMP_FI_VIDEO")) film_turn_ = std::atoi(s);
    log_ = log;
    std::thread([this] {
      pthread_setname_np("fi show");
      pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
      Run();
    }).detach();
    return true;
  }

  // A program for the made picture out of other text (trials).
  id<MTLRenderPipelineState> Other(id<MTLLibrary> from, NSString* fs) {
    MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [from newFunctionWithName:@"fi_at_vs"];
    d.fragmentFunction = [from newFunctionWithName:fs];
    d.colorAttachments[0].pixelFormat = layer_.pixelFormat;
    d.depthAttachmentPixelFormat = MTLPixelFormatDepth16Unorm;
    return [layer_.device newRenderPipelineStateWithDescriptor:d error:nil];
  }
  id<MTLDevice> Device() const { return layer_.device; }

  // Encoding thread: `j` is shown when the GPU is done with `cmd`.
  void Submit(id<MTLCommandBuffer> cmd, const Job& job) {
    Job j = job;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer> b) {
      {
        std::lock_guard<std::mutex> l(mu_);
        jobs_.push_back(j);
        cv_.notify_one();
      }
      guard.Ran(b.GPUStartTime, b.GPUEndTime, true, j.with);
    }];
  }

  // The made picture (`gen`) or the real one into `to`.
  template <class S = int>
  void Draw(id<MTLCommandBuffer> cb, id<MTLTexture> to, const Job& j, bool gen, const S* alt = nullptr) {
    const char* name = nullptr;
    bool marks_only = false;
    id<MTLRenderPipelineState> plain = plain_p_, full_one = full_p_;
    if constexpr (!std::is_same_v<S, int>) if (alt) name = alt->name, marks_only = alt->marks_only, plain = alt->plain ? alt->plain : plain, full_one = alt->full ? alt->full : full_one;
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = to;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    if (!gen) {
      id<MTLRenderCommandEncoder> e = name ? TimedRender(cb, rp, name) : [cb renderCommandEncoderWithDescriptor:rp];
      const struct { int same, mark; } c = {to.width == j.real.width && to.height == j.real.height, j.mark};
      [e setRenderPipelineState:pipe_];
      [e setFragmentTexture:j.real atIndex:0];
      [e setFragmentBytes:&c length:sizeof c atIndex:0];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [e endEncoding];
      return;
    }
    rp.depthAttachment.texture = mask_;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.clearDepth = 1;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    id<MTLRenderCommandEncoder> e = name ? TimedRender(cb, rp, name) : [cb renderCommandEncoderWithDescriptor:rp];
    const FiMade& m = j.made;
    const __unsafe_unretained id<MTLTexture> in[] = {m.z, m.cur, m.prev, m.still, m.reach, m.half, m.zp, j.real};
    [e setFragmentTextures:in withRange:NSMakeRange(0, 8)];
    [e setFragmentBytes:&m.p length:sizeof m.p atIndex:0];
    [e setVertexBytes:&m.p length:sizeof m.p atIndex:0];
    [e setVertexTexture:m.agree atIndex:0];
    [e setVertexTexture:m.reach atIndex:1];
    const NSUInteger tiles = m.reach.width * m.reach.height;
    // the difficult tiles into the depth, then each program once over the whole picture where the mark lets it, then the road around the car
    [e setRenderPipelineState:mark_p_];
    [e setDepthStencilState:write_];
    [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:tiles];
    for (int full = 0; full < 2 && !marks_only; full++) {
      const float z = full ? 0.6f : 0.7f;
      [e setVertexBytes:&z length:sizeof z atIndex:1];
      [e setRenderPipelineState:full ? full_one : plain];
      [e setDepthStencilState:full ? behind_ : nearer_];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [e setDepthStencilState:any_];
    [e setRenderPipelineState:ground_p_];
    [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:tiles];
    if (edge_p_ && m.p.pad2 > 0) {
      [e setRenderPipelineState:edge_p_];
      [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:tiles];
    }
    if (j.mark) {
      [e setRenderPipelineState:square_p_];
      [e setScissorRect:(MTLScissorRect){40, 40, 32, 32}];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [e endEncoding];
  }

 private:
  void Run() {
    for (;;) {
      Job j;
      size_t behind;
      {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return !jobs_.empty(); });
        j = jobs_.front();
        jobs_.pop_front();
        behind = jobs_.size();
      }
      @autoreleasepool {
        const int k = j.with ? made_++ % 150 : -1;  // RECOMP_FI_SAVE=n: n times the real frame before, the made one and the real one
        if (k == 74 && saved_ < save_) Save(j, false, 'a');
        if (k == 75 && saved_ < save_) Save(j, true, 'g'), Save(j, false, 'r'), saved_++;
        const bool made = j.with && behind == 0;  // behind: only the real ones, to catch up
        if (made) One(j, true);
        One(j, false);
        Film(j, made);
      }
    }
  }

  void Save(const Job& j, bool gen, char what) {
    const NSUInteger w = j.real.width, h = j.real.height;
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:layer_.pixelFormat width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> t = [layer_.device newTextureWithDescriptor:d];
    id<MTLBuffer> b = [layer_.device newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    Draw(cb, t, j, gen);
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                     toBuffer:b destinationOffset:0 destinationBytesPerRow:w * 4 destinationBytesPerImage:w * h * 4];
    [bl endEncoding];
    NSString* path = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"fs_%02d_%c.jpg", saved_, what]];
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
      dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        @autoreleasepool {
          FiWriteJpeg(static_cast<const uint8_t*>(b.contents), w, h, path);
        }
      });
    }];
    [cb commit];
  }

  // RECOMP_FI_VIDEO=T: turn T (at most 600 frames) as a film, tmp/fs_video.mov, in the order a 60 Hz screen shows them: the made picture of the
  // k-th frame at 2k/60 s, the real one at (2k+1)/60 s. Without the even ones it is the same drive as it looks without the generation.
  void Film(const Job& j, bool made) {
    if (film_turn_ <= 0 || film_state_ == 2) return;
    if (film_state_ == 0) {
      if (j.turn != film_turn_ || !made) return;
      film_state_ = OpenFilm(j.real.width, j.real.height) ? 1 : 2;
      if (film_state_ == 2) return;
      film_first_ = j.serial;
    }
    const bool end = j.turn != film_turn_ || film_k_ >= 600;
    if (!end) {
      if (made) Picture(j, true, 2 * film_k_);
      Picture(j, false, 2 * film_k_ + 1);
      film_k_++;
      return;
    }
    film_state_ = 2;
    char s[96];
    std::snprintf(s, sizeof s, "fv %llu %llu %d", (unsigned long long)film_first_, (unsigned long long)j.serial, film_k_);
    log_(s);
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];  // after the last picture of this queue
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
      dispatch_async(film_q_, ^{
        [film_in_ markAsFinished];
        [film_ finishWritingWithCompletionHandler:^{
          std::fprintf(stderr, "fi: film %s, %d pictures, %d left out\n", film_.status == AVAssetWriterStatusCompleted ? "written" : "failed", film_ok_, film_out_.load());
          film_ = nil, film_in_ = nil, film_to_ = nil;
        }];
      });
    }];
    [cb commit];
  }

  bool OpenFilm(NSUInteger w, NSUInteger h) {
    NSString* path = [NSTemporaryDirectory() stringByAppendingPathComponent:@"fs_video.mov"];
    [[NSFileManager defaultManager] removeItemAtPath:path error:nil];
    NSError* err = nil;
    film_ = [AVAssetWriter assetWriterWithURL:[NSURL fileURLWithPath:path] fileType:AVFileTypeQuickTimeMovie error:&err];
    if (!film_) return false;
    NSDictionary* set = @{
      AVVideoCodecKey : AVVideoCodecTypeHEVC, AVVideoWidthKey : @(w), AVVideoHeightKey : @(h),
      AVVideoCompressionPropertiesKey : @{AVVideoAverageBitRateKey : @(30000000), AVVideoExpectedSourceFrameRateKey : @(60), AVVideoMaxKeyFrameIntervalDurationKey : @(1.0), AVVideoAllowFrameReorderingKey : @NO},
    };
    film_in_ = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:set];
    film_in_.expectsMediaDataInRealTime = YES;
    film_to_ = [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:film_in_ sourcePixelBufferAttributes:@{
      (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA), (id)kCVPixelBufferWidthKey : @(w), (id)kCVPixelBufferHeightKey : @(h),
      (id)kCVPixelBufferIOSurfacePropertiesKey : @{}, (id)kCVPixelBufferMetalCompatibilityKey : @YES,
    }];
    if (![film_ canAddInput:film_in_]) return false;
    [film_ addInput:film_in_];
    if (![film_ startWriting] || !film_to_.pixelBufferPool) return false;
    [film_ startSessionAtSourceTime:kCMTimeZero];
    if (CVMetalTextureCacheCreate(nullptr, nullptr, layer_.device, nullptr, &film_cache_) != kCVReturnSuccess) return false;
    film_q_ = dispatch_queue_create("fi film", DISPATCH_QUEUE_SERIAL);
    std::fprintf(stderr, "fi: film of turn %d started\n", film_turn_);
    return true;
  }

  void Picture(const Job& j, bool gen, int at) {
    CVPixelBufferRef pb = nullptr;
    NSDictionary* most = @{(id)kCVPixelBufferPoolAllocationThresholdKey : @12};
    if (CVPixelBufferPoolCreatePixelBufferWithAuxAttributes(nullptr, film_to_.pixelBufferPool, (__bridge CFDictionaryRef)most, &pb) != kCVReturnSuccess) return void(film_out_++);
    CVMetalTextureRef ref = nullptr;
    if (CVMetalTextureCacheCreateTextureFromImage(nullptr, film_cache_, pb, nullptr, MTLPixelFormatBGRA8Unorm, j.real.width, j.real.height, 0, &ref) != kCVReturnSuccess) return CVPixelBufferRelease(pb), void(film_out_++);
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    Draw(cb, CVMetalTextureGetTexture(ref), j, gen);
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
      CFRelease(ref);
      dispatch_async(film_q_, ^{
        for (int i = 0; i < 60 && !film_in_.readyForMoreMediaData; i++) usleep(1000);
        if (film_in_.readyForMoreMediaData && [film_to_ appendPixelBuffer:pb withPresentationTime:CMTimeMake(at, 60)]) film_ok_++;
        else film_out_++;
        CVPixelBufferRelease(pb);
      });
    }];
    [cb commit];
  }

  void One(const Job& j, bool gen) {
    id<CAMetalDrawable> d = [layer_ nextDrawable];
    if (!d) {
      if (!gen) log_("s 0");
      return;
    }
    if (gen) {  // waited too long for the screen (the next frame is there: its pictures replace these soon), or its size is changing
      std::lock_guard<std::mutex> l(mu_);
      if (!jobs_.empty() || d.texture.width != j.real.width || d.texture.height != j.real.height) return;
    }
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    Draw(cb, d.texture, j, gen);
    const uint64_t serial = j.serial;
    const double called = j.called;
    const int edges = gen && j.made.p.pad2 > 0;
    Log log = log_;
    [d addPresentedHandler:^(id<MTLDrawable> shown) {
      char s[96];
      if (!gen) std::snprintf(s, sizeof s, "s %.4f", shown.presentedTime), log(s);
      std::snprintf(s, sizeof s, "fs %llu %d %.4f %.4f", (unsigned long long)serial, gen ? 1 : 0, shown.presentedTime, called);
      log(s);
    }];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
      char s[96];
      std::snprintf(s, sizeof s, "fg %llu %d %.4f %.4f %d", (unsigned long long)serial, gen ? 1 : 0, b.GPUStartTime, b.GPUEndTime, edges);
      log(s);
      guard.Ran(b.GPUStartTime, b.GPUEndTime, false, true);
    }];
    [cb presentDrawable:d afterMinimumDuration:j.half_rate ? 1.0 / 30 : 1.0 / 60];
    [cb commit];
  }

  id<MTLRenderPipelineState> pipe_ = nil, mark_p_ = nil, plain_p_ = nil, full_p_ = nil, ground_p_ = nil, square_p_ = nil, edge_p_ = nil;
 public:
  struct Set { id<MTLRenderPipelineState> plain = nil, full = nil; const char* name = nullptr; bool marks_only = false; };
 private:
  id<MTLDepthStencilState> write_ = nil, nearer_ = nil, behind_ = nil, any_ = nil;
  id<MTLTexture> mask_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  CAMetalLayer* layer_ = nil;
  Log log_ = nullptr;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Job> jobs_;
  int save_ = 0, saved_ = 0, made_ = 0;
  int film_turn_ = 0, film_state_ = 0, film_k_ = 0, film_ok_ = 0;  // state: 0 waits, 1 records, 2 done
  std::atomic<int> film_out_{0};
  uint64_t film_first_ = 0;
  AVAssetWriter* film_ = nil;
  AVAssetWriterInput* film_in_ = nil;
  AVAssetWriterInputPixelBufferAdaptor* film_to_ = nil;
  CVMetalTextureCacheRef film_cache_ = nullptr;
  dispatch_queue_t film_q_ = nil;
};

// RECOMP_FI_WALK=1 (test drives on foot, route "broker"): the player walks and the camera turns, by the engine's own test input, a file it reads
// while it runs (<ID>_INPUT_LIVE, <ID>_TEST_PAD). The names are set before the program starts; the lines come from a thread of their own.
inline std::string& FiWalkFile() { static std::string s; return s; }
__attribute__((constructor)) static void FiWalkInit() {
  const char *on = std::getenv("RECOMP_FI_WALK"), *home = std::getenv("HOME");
  if (!on || (*on != '1' && *on != '2') || !home) return;
  FiWalkFile() = std::string(home) + "/tmp/fi_walk.txt";
  if (FILE* f = std::fopen(FiWalkFile().c_str(), "w")) std::fclose(f); else { FiWalkFile().clear(); return; }
  setenv("GTAIV_INPUT_LIVE", FiWalkFile().c_str(), 1);
  setenv("GTAIV_TEST_PAD", "1", 1);
}
inline void FiWalkStart() {
  static std::atomic<bool> begun{false};
  if (FiWalkFile().empty() || begun.exchange(true)) return;
  std::fprintf(stderr, "fi: walking on\n");
  const bool run = *std::getenv("RECOMP_FI_WALK") == '2';
  std::thread([run] {
    auto say = [](const char* s) { if (FILE* f = std::fopen(FiWalkFile().c_str(), "a")) { std::fputs(s, f); std::fclose(f); } };
    usleep(15000000);
    for (int k = 0; run && k < 90; k++) {  // running, four seconds each, the camera half around and back
      say("stick lefty -1 3.8\n"); say("pad a 3.6\n");
      usleep(800000); say(k % 2 ? "stick rightx -0.9 0.9\n" : "stick rightx 0.9 0.9\n");
      usleep(1800000); say(k % 2 ? "stick rightx 0.7 0.6\n" : "stick rightx -0.7 0.6\n");
      usleep(1400000);
    }
    for (int k = 0; !run && k < 60; k++) {  // six seconds each: ahead all the time, by the stick and every third time by the key; the camera to and fro
      say(k % 3 == 2 ? "key W 5.6\n" : "stick lefty -1 5.6\n");
      usleep(1500000); say(k % 2 ? "stick rightx -0.5 1.2\n" : "stick rightx 0.5 1.2\n");
      usleep(2500000); say(k % 2 ? "stick rightx 0.35 0.8\n" : "stick rightx -0.35 0.8\n");
      usleep(2000000);
    }
  }).detach();
}

class FiLive {
 public:
  struct Job {
    __unsafe_unretained id<MTLTexture> back, depth;
    float m[16], near_plane, far_plane, open[2];
    uint64_t k;
    int turn;
    bool reversed, make, on, kept, early;
  };

  bool On() {
    if (turn_ < 0) {
      const char* e = std::getenv("RECOMP_FI");
      turn_ = e ? std::atoi(e) : 0;
      FiWalkStart();
      const char* k = std::getenv("RECOMP_FI_MARK");
      mark_ = k && *k == '1';
      const char* sp = std::getenv("RECOMP_FI_SPLIT");
      split_ = sp && *sp == '1';
      const char* tr = std::getenv("RECOMP_FI_TRIALS");
      trials_ = tr && *tr > '0', only_ = trials_ && *tr > '1' ? *tr - '2' : -1;  // 2..8: one group only
    }
    return turn_ > 0 && !failed_;
  }

  bool Ensure(id<MTLDevice> dev, CAMetalLayer* layer, NSUInteger w, NSUInteger h, FiShow::Log log) {
    if (hist_[0]) return hist_[0].width == w && hist_[0].height == h;
    failed_ = true;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kFiShader8) options:nil error:&err];
    if (!lib) return std::fprintf(stderr, "fi: %s\n", err.localizedDescription.UTF8String), false;
    auto tex = [&](MTLPixelFormat f, NSUInteger tw, NSUInteger th) {
      MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:tw height:th mipmapped:NO];
      d.storageMode = MTLStorageModePrivate;
      d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | (f == MTLPixelFormatBGRA8Unorm ? 0 : MTLTextureUsageShaderWrite);
      return [dev newTextureWithDescriptor:d];
    };
    auto pipe = [&](id<MTLLibrary> from, NSString* fs, MTLPixelFormat f, MTLPixelFormat second = MTLPixelFormatInvalid) {
      MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
      pd.vertexFunction = [lib newFunctionWithName:@"fi_vs"];
      pd.fragmentFunction = [from newFunctionWithName:fs];
      pd.colorAttachments[0].pixelFormat = f;
      pd.colorAttachments[1].pixelFormat = second;
      NSError* e2 = nil;
      id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:pd error:&e2];
      if (!p) std::fprintf(stderr, "fi: %s: %s\n", fs.UTF8String, e2.localizedDescription.UTF8String);
      return p;
    };
    const MTLPixelFormat F = MTLPixelFormatRGBA16Float, L = MTLPixelFormatR8Unorm, B = MTLPixelFormatBGRA8Unorm;
    const NSUInteger tw = w / 16, th = (h + 15) / 16;
    static const char* const kSteps[8] = {"luma", "search", "agree", "object", "half", "tile", "reach", "less"};
    for (int i = 0; i < 8; i++) {
      NSError* e2 = nil;
      step_p_[i] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithFormat:@"fi_%s_cs", kSteps[i]]] error:&e2];
      if (!step_p_[i]) return std::fprintf(stderr, "fi: %s: %s\n", kSteps[i], e2.localizedDescription.UTF8String), false;
    }
    body_p_ = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fi_body_cs"] error:&err];
    if (!body_p_) return std::fprintf(stderr, "fi: body: %s\n", err.localizedDescription.UTF8String), false;
    // The renderer's own programs, extended (each runs once a frame over the whole picture anyway): the sharpening (rcas_half_fs, rcas.h) writes the
    // picture before the HUD a second time and its brightness in half size, the antialiasing (taa_fs) the distances. So neither is read again here.
    const char* rcas = std::getenv("RECOMP_RCAS_HALF");
    if (rcas && !std::strcmp(rcas, "1")) {
      std::string src = kRcasMsl;
      auto swap = [&](const char* a, const char* b) { const size_t at = src.find(a); if (at == std::string::npos || src.find(a, at + 1) != std::string::npos) return false; src.replace(at, std::strlen(a), b); return true; };
      for (int early = 0; early < 2; early++) {
        src = kRcasMsl;
        if (swap("fragment half4 rcas_half_fs(float4 pos [[position]],", early ? "struct FiTwo { half4 a [[color(0)]]; half4 b [[color(1)]]; };\nfragment FiTwo fi_rcas_fs(float4 pos [[position]], texture2d<half, access::write> fi_two [[texture(1)]],"
                                                                               : "struct FiTwo { half4 a [[color(0)]]; half4 b [[color(1)]]; };\nfragment FiTwo fi_rcas_fs(float4 pos [[position]],") &&
            swap("  return half4(saturate((lobe * (b + d + h + f) + e) / (4.0h * lobe + 1.0h)), 1.0h);",
                 early ? "  FiTwo o; o.a = o.b = half4(saturate((lobe * (b + d + h + f) + e) / (4.0h * lobe + 1.0h)), 1.0h);\n"
                         "  const half fi_l = quad_sum(dot(o.a.rgb, half3(0.25h, 0.5h, 0.25h))) * 0.25h; const uint2 fi_at = uint2(pos.xy); if (all((fi_at & 1) == 0)) fi_two.write(half4(fi_l), fi_at / 2);\n  return o;"
                       : "  FiTwo o; o.a = o.b = half4(saturate((lobe * (b + d + h + f) + e) / (4.0h * lobe + 1.0h)), 1.0h); return o;")) {
          id<MTLLibrary> two = [dev newLibraryWithSource:@(src.c_str()) options:nil error:&err];
          if (two) sharpen_p_[early] = pipe(two, @"fi_rcas_fs", B, B);
        }
      }
      if (!sharpen_p_[0]) std::fprintf(stderr, "fi: no sharpening with two targets, the picture is copied\n");
      if (sharpen_p_[1] && !msl_.empty()) {
        const bool lean = msl_.find("half4 taa_resolve_lean(") != std::string::npos;  // (RECOMP_TAA_LEAN: a leaner resolve with the same result)
        id<MTLLibrary> more = [dev newLibraryWithSource:@(((lean ? "#define FI_LEAN 1\n" : "") + msl_ + kFiTaaShader).c_str()) options:nil error:&err];
        if (!more) std::fprintf(stderr, "fi: %s\n", err.localizedDescription.UTF8String);
        else taa_p_[0] = pipe(more, @"fi_taa_fs", F, B), taa_p_[1] = lean ? pipe(more, @"fi_taa_lean_fs", F, B) : taa_p_[0];
      }
      const char* e = std::getenv("RECOMP_FI_EARLY");  // 0: read again as before; 2: by turns of 150 frames
      early_ = !taa_p_[0] || !taa_p_[1] ? 0 : e ? std::atoi(e) : 1;
    }
    for (int i = 0; i < 2; i++) luma_[i] = tex(L, w / 4, h / 4), search_[i] = tex(F, tw, th), agree_[i] = tex(F, tw, th), object_[i] = tex(F, w / 4, h / 4), half_[i] = tex(F, w / 2, h / 2), reach_[i] = tex(F, tw, th);
    for (int i = 0; i < 3; i++) z_[i] = tex(MTLPixelFormatR16Float, w / 4, h / 4), hist_[i] = tex(B, w, h);
    body_ = tex(MTLPixelFormatRGBA32Float, 4, 1);
    tile_ = tex(F, tw, th), far_ = tex(F, tw, th), hz_ = tex(MTLPixelFormatR16Float, w / 2, h / 2), two_ = tex(MTLPixelFormatR16Float, w / 2, h / 2);
    if (!show_.Start(dev, lib, layer, w, h, log)) return hist_[0] = nil, false;
    failed_ = false;
    running_.store(true, std::memory_order_release);
    std::fprintf(stderr, "fi: frame generation on, %lux%lu%s%s\n", (unsigned long)w, (unsigned long)h, turn_ >= 30 ? ", by turns" : "", early_ ? ", with the antialiasing and the sharpening" : sharpen_p_[0] ? ", kept by the sharpening" : "");
    return true;
  }

  // The renderer's shader source with taa_resolve (before Ensure).
  bool Wants() const { return msl_.empty(); }
  void Source(std::string msl) { msl_ = std::move(msl); }

  // Recording thread, before the antialiasing and the sharpening of a w x h picture: the programs to use in place of the renderer's (nil: its own), and
  // what they write besides: the picture (second target of the sharpening), its brightness (texture 1), the distances (textures 3 and 4 of the antialiasing).
  struct Extra {
    __unsafe_unretained id<MTLRenderPipelineState> taa, sharpen;
    __unsafe_unretained id<MTLTexture> keep, two, hz, z;
  };
  Extra Keep(NSUInteger w, NSUInteger h, bool lean = false) {
    Plan();
    kept_ = on_now_ && sharpen_p_[0] && hist_[0] && hist_[0].width == w && hist_[0].height == h;
    if (!kept_) return {};
    was_early_ = early_ == 1 || (early_ == 2 && (k_ / 150) % 2 == 0);
    Extra x{};
    x.keep = hist_[k_ % 3], x.sharpen = sharpen_p_[was_early_];
    if (was_early_) x.taa = taa_p_[lean], x.two = two_, x.hz = hz_, x.z = z_[k_ % 3];
    return x;
  }

  // Recording thread, after the antialiasing.
  void Next(Job* j, double now, bool reset) {
    if (!planned_) Plan(), kept_ = false;
    planned_ = false;
    const double dt = now - last_;
    last_ = now;
    j->k = k_;
    j->turn = turn_ < 30 ? 1 : int(frame_ / turn_);
    j->on = on_now_;
    j->kept = kept_;
    j->early = kept_ && was_early_;
    j->make = on_now_ && have_ && !reset && dt < 0.07;
    have_ = on_now_;
    if (on_now_) k_++;
    frame_++;
  }

  // Encoding thread: after the antialiasing, before the HUD. The picture itself is drawn when the display gets it (FiShow::Draw).
  void Encode(id<MTLCommandBuffer> cmd, const Job& j) {
    fresh_ = true, with_ = j.make, on_ = j.on, at_ = j.turn;
    if (!j.on) return;
    const int s = int(j.k & 1), o = s ^ 1, now = int(j.k % 3), then = int((j.k + 2) % 3);
    id<MTLTexture> cur = hist_[now];
    if (!j.kept) {
      id<MTLBlitCommandEncoder> bl = TimedBlit(cmd, "fi keep");
      [bl copyFromTexture:j.back toTexture:cur];
      [bl endEncoding];
    }
    FiParams p = {};
    std::memcpy(p.m, j.m, sizeof p.m);
    p.size[0] = float(cur.width), p.size[1] = float(cur.height);
    p.rev = j.reversed, p.n = j.near_plane, p.f = j.far_plane, p.still = 12;
    p.open[0] = j.open[0], p.open[1] = j.open[1];
    // One compute encoder for all: each step is small, and a render pass of its own costs more than what it draws.
    // (RECOMP_FI_SPLIT=1: every eighth frame one each, to see what each costs.)
    static constexpr const char* kNames[8] = {"fi a luma", "fi a search", "fi a agree", "fi a object", "fi a half", "fi a tile", "fi a reach", "fi a less"};
    const bool split = split_ && j.k % 8 == 0;
    id<MTLComputeCommandEncoder> all = split ? nil : TimedCompute(cmd, j.early ? "fi steps early" : "fi steps");
    auto step = [&](int i, std::initializer_list<id<MTLTexture>> in, std::initializer_list<id<MTLTexture>> to) {
      if (split) all = TimedCompute(cmd, kNames[i]);
      [all setBytes:&p length:sizeof p atIndex:0];
      [all setComputePipelineState:step_p_[i]];
      NSUInteger k = 0, o = 8;
      for (id<MTLTexture> t : in) [all setTexture:t atIndex:k++];
      for (id<MTLTexture> t : to) [all setTexture:t atIndex:o++];
      [all dispatchThreads:MTLSizeMake((*to.begin()).width, (*to.begin()).height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
      if (split) [all endEncoding];
    };
    if (j.early) step(7, {two_}, {luma_[s]});
    else step(0, {cur, j.depth}, {luma_[s], z_[now], hz_});
    if (j.make) {
      step(1, {z_[now], luma_[s], luma_[o], search_[o], z_[then]}, {search_[s]});
      step(2, {search_[s]}, {agree_[s]});
      if (split) all = TimedCompute(cmd, "fi a body");
      [all setBytes:&p length:sizeof p atIndex:0];
      [all setComputePipelineState:body_p_];
      [all setTexture:agree_[s] atIndex:0]; [all setTexture:z_[now] atIndex:1]; [all setTexture:z_[then] atIndex:2]; [all setTexture:luma_[s] atIndex:3]; [all setTexture:luma_[o] atIndex:4]; [all setTexture:body_ atIndex:8];
      [all setThreadgroupMemoryLength:5184 atIndex:0]; [all setThreadgroupMemoryLength:80 atIndex:1]; [all setThreadgroupMemoryLength:24576 atIndex:2];
      [all dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(512, body_p_.maxTotalThreadsPerThreadgroup), 1, 1)];
      if (split) [all endEncoding];
      step(3, {z_[now], luma_[s], luma_[o], agree_[s], z_[then], body_}, {object_[s]});
      step(4, {hz_, object_[s]}, {half_[s]});
      step(5, {half_[s]}, {tile_, far_});
      step(6, {tile_, far_}, {reach_[s]});
    }
    if (!split) [all endEncoding];
    if (!j.make) return;
    made_.z = z_[now], made_.cur = cur, made_.prev = hist_[then], made_.still = object_[s], made_.reach = reach_[s], made_.half = half_[s], made_.zp = z_[then], made_.agree = agree_[s];
    p.pad2 = edges_ == 2 ? float(j.k / 64 & 1) : edges_;
    made_.p = p;
    s_ = s, now_ = now, then_ = then;
    group_ = trials_ && j.k % 4 == 1 ? only_ >= 0 ? only_ : int((j.k / 4) % 7) : -1;
    if (group_ >= 3) Trials(cmd, FiShow::Job{}, j.depth);
  }

  // Encoding thread, at the frame's end: takes over showing `real`.
  void Show(id<MTLCommandBuffer> cmd, id<MTLTexture> real, uint64_t serial, double called) {
    const FiShow::Job shown = Of(real, serial, called);
    if (group_ >= 0 && group_ < 3 && shown.with) Trials(cmd, shown, nil);
    show_.Submit(cmd, shown);
    fresh_ = false;
  }
  bool Shows() const { return hist_[0] != nil && !failed_; }
  // Completion handlers, for the size of the scene: see FiGuard::CountsAs.
  double CountsAs(double ms, bool smallest) const { return running_.load(std::memory_order_acquire) ? show_.guard.CountsAs(ms, smallest) : ms; }
  // For the check on the Mac: the made picture into `to`; false if there is none.
  bool Made(id<MTLCommandBuffer> cmd, id<MTLTexture> to, id<MTLTexture> real) {
    if (!with_) return false;
    show_.Draw(cmd, to, Of(real, 0, 0), true);
    return true;
  }

  // RECOMP_FI_TRIALS=1 (measuring only): every fourth frame a few other ways of making the same, each in a pass of its own, into pictures nobody sees.
  struct Swap { const char *a, *b; };
  id<MTLLibrary> Text(std::initializer_list<Swap> subs) {
    std::string t = kFiShader8;
    for (const Swap& x : subs) {
      const size_t at = t.find(x.a);
      if (at == std::string::npos || t.find(x.a, at + 1) != std::string::npos) return std::fprintf(stderr, "fi: trial text not found: %.50s\n", x.a), nil;
      t.replace(at, std::strlen(x.a), x.b);
    }
    NSError* err = nil;
    id<MTLLibrary> lib = [show_.Device() newLibraryWithSource:@(t.c_str()) options:nil error:&err];
    if (!lib) std::fprintf(stderr, "fi: trial: %s\n", err.localizedDescription.UTF8String);
    return lib;
  }
  void StartTrials() {
    id<MTLDevice> dev = show_.Device();
    static const Swap hud1{"  if (Most(abs(r - cur.read(at).rgb)) > 0.008h) return half4(r, 1);\n", ""}, hud2{"  if (Most(abs(full - cur.read(at).rgb)) > 0.008h) return half4(full, 1);\n", ""};
    static const Swap once1{"  const float4 then = half_.sample(n, q - half_.sample(n, q - here.xy * 0.5).xy * 0.5);\n", "  const float4 then = here;\n"};
    static const Swap few1{"    const int r = step > 3 ? 2 : 1; float2 centre = best;", "    const int r = 1; float2 centre = best;"}, few2{"      const int r = step > 3 ? 2 : 1; float2 centre = at;", "      const int r = 1; float2 centre = at;"};
    static const Swap late{"  float2 best = 0; half low = 1e3h;\n  for (int start = 0; start < 1; start++) {",
                           "  { float was2 = 0; for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) was2 += before.sample(n, in.uv + float2(x, y) * 16 * px).z;\n"
                           "    if (was2 < 2) { const float4 other = Traffic(in.uv, zc, cur, prev, zp, p); return other.w > 0 ? float4(other.xy, none < cam ? 1 : 0, other.w) : float4(0, 0, none < cam ? 1 : 0, 0); } }\n"
                           "  float2 best = 0; half low = 1e3h;\n  for (int start = 0; start < 1; start++) {"};
    static const Swap one1{"  return Between(q, then.xy, max(here.w, then.w), true, cur, prev);\n}", "  return half4(cur.sample(s, q - then.xy * 0.5).rgb, max(here.w, then.w) > 0 ? 0 : 1);\n}"};
    static const Swap narrow{"for (int x = -8; x <= 8; x++) {  // up to 256", "for (int x = -4; x <= 4; x++) {  // up to 256"};
    id<MTLLibrary> plain = Text({}), nohud = Text({hud1, hud2}), single = Text({once1}), small = Text({hud1, hud2, once1}), few = Text({few1, few2, late}), late1 = Text({late}), slim = Text({narrow}), alone = Text({one1});
    if (!plain || !nohud || !single || !small || !few || !slim || !late1 || !alone) return;
    pic_[0] = {show_.Other(plain, @"fi_plain_fs"), show_.Other(plain, @"fi_full_fs"), "fi v picture"};
    pic_[1] = {show_.Other(nohud, @"fi_plain_fs"), show_.Other(nohud, @"fi_full_fs"), "fi v picture, no hud"};
    pic_[2] = {show_.Other(single, @"fi_plain_fs"), show_.Other(single, @"fi_full_fs"), "fi v picture, one read"};
    pic_[3] = {show_.Other(small, @"fi_plain_fs"), show_.Other(small, @"fi_plain_fs"), "fi v picture, all easy"};
    pic_[4] = {show_.Other(alone, @"fi_plain_fs"), show_.Other(alone, @"fi_full_fs"), "fi v picture, one source"};
    bool good = true;
    auto kern = [&](id<MTLLibrary> l, NSString* f) {
      NSError* e2 = nil;
      id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[l newFunctionWithName:f] error:&e2];
      if (!p) std::fprintf(stderr, "fi: trial %s: %s\n", f.UTF8String, e2.localizedDescription.UTF8String), good = false;
      return p;
    };
    few_p_ = kern(few, @"fi_search_cs"), slim_p_ = kern(slim, @"fi_reach_cs"), nothing_p_ = kern(plain, @"fi_nothing_cs"), late_p_ = kern(late1, @"fi_search_cs"), halftile_p_ = kern(plain, @"fi_halftile_cs");
    static NSString* const kNine[4] = {@"fi_begin_cs", @"fi_attached_cs", @"fi_traffic_cs", @"fi_reachn_cs"};
    for (int i = 0; i < 4; i++) nine_p_[i] = kern(plain, kNine[i]);
    static const uint32_t kBegin[8] = {0, 1, 1, 0, 0, 1, 1, 0};
    work_ = [dev newBufferWithBytes:kBegin length:32 options:MTLResourceStorageModeShared];
    for (int i = 0; i < 2; i++) list_[i] = [dev newBufferWithLength:tile_.width * tile_.height * 4 options:MTLResourceStorageModePrivate];
    auto pipe = [&](NSString* fs, bool two) {
      MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
      d.vertexFunction = [plain newFunctionWithName:@"fi_vs"], d.fragmentFunction = [plain newFunctionWithName:fs];
      d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float, d.colorAttachments[1].pixelFormat = two ? MTLPixelFormatRGBA16Float : MTLPixelFormatInvalid;
      return [dev newRenderPipelineStateWithDescriptor:d error:nil];
    };
    static NSString* const kDrawn[6] = {@"fi_search_fs", @"fi_agree_fs", @"fi_object_fs", @"fi_half_fs", @"fi_tile_fs", @"fi_reach_fs"};
    for (int i = 0; i < 6; i++) drawn_p_[i] = pipe(kDrawn[i], i == 4);
    auto like = [&](id<MTLTexture> t, MTLTextureUsage u) {
      MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t.pixelFormat width:t.width height:t.height mipmapped:NO];
      d.storageMode = MTLStorageModePrivate, d.usage = u;
      return [dev newTextureWithDescriptor:d];
    };
    const MTLTextureUsage R = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, C = R | MTLTextureUsageShaderWrite;
    spare_ = like(hist_[0], R), spare_tile_[0] = like(tile_, C), spare_tile_[1] = like(tile_, C), spare_object_ = like(object_[0], R), spare_half_ = like(half_[0], R), spare_half_c_ = like(half_[0], C), spare_luma_ = like(luma_[0], C), spare_z_ = like(z_[0], C), spare_hz_ = like(hz_, C), drawn_tile_[0] = like(tile_, R), drawn_tile_[1] = like(tile_, R);
    for (const FiShow::Set& x : pic_) good = good && x.plain && x.full;
    for (id<MTLRenderPipelineState> x : drawn_p_) good = good && x;
    if (!good) return void(std::fprintf(stderr, "fi: no trials\n"));
    std::fprintf(stderr, "fi: trials on\n");
    ready_.store(true, std::memory_order_release);
  }
  void Trials(id<MTLCommandBuffer> cmd, const FiShow::Job& j, id<MTLTexture> depth) {
    static bool asked = false;
    if (!asked) {
      asked = true;
      dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ StartTrials(); });  // lives as long as the game
    }
    if (!ready_.load(std::memory_order_acquire)) return;
    const int s = s_, o = s ^ 1, group = group_;
    auto run = [&](const char* name, id<MTLComputePipelineState> p, std::initializer_list<id<MTLTexture>> in, std::initializer_list<id<MTLTexture>> to, int times = 1) {
      id<MTLComputeCommandEncoder> e = TimedCompute(cmd, name);
      [e setBytes:&made_.p length:sizeof made_.p atIndex:0];
      [e setComputePipelineState:p];
      NSUInteger k = 0, l = 8;
      for (id<MTLTexture> t : in) [e setTexture:t atIndex:k++];
      for (id<MTLTexture> t : to) [e setTexture:t atIndex:l++];
      for (int i = 0; i < times; i++) {
        if (times > 1) [e setTexture:spare_tile_[i & 1] atIndex:0], [e setTexture:spare_tile_[~i & 1] atIndex:8];
        [e dispatchThreads:MTLSizeMake((*to.begin()).width, (*to.begin()).height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
      }
      [e endEncoding];
    };
    auto draw = [&](const char* name, int i, std::initializer_list<id<MTLTexture>> in, id<MTLTexture> to, id<MTLTexture> second = nil) {
      MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.colorAttachments[0].texture = to, rp.colorAttachments[0].loadAction = MTLLoadActionDontCare, rp.colorAttachments[0].storeAction = MTLStoreActionStore;
      if (second) rp.colorAttachments[1].texture = second, rp.colorAttachments[1].loadAction = MTLLoadActionDontCare, rp.colorAttachments[1].storeAction = MTLStoreActionStore;
      id<MTLRenderCommandEncoder> e = TimedRender(cmd, rp, name);
      [e setRenderPipelineState:drawn_p_[i]];
      [e setFragmentBytes:&made_.p length:sizeof made_.p atIndex:0];
      NSUInteger k = 0;
      for (id<MTLTexture> t : in) [e setFragmentTexture:t atIndex:k++];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [e endEncoding];
    };
    if (group == 0) return show_.Draw(cmd, spare_, j, true, &pic_[0]), show_.Draw(cmd, spare_, j, true, &pic_[1]);
    if (group == 1) return show_.Draw(cmd, spare_, j, true, &pic_[2]), show_.Draw(cmd, spare_, j, true, &pic_[3]);
    if (group == 2) {
      FiShow::Set copy{nil, nil, "fi v copy"}, marks{nil, nil, "fi v picture, marks only", true}, drawn{nil, nil, "fi v picture, drawn half"};
      FiShow::Job other = j;
      other.made.half = spare_half_;
      show_.Draw(cmd, spare_, j, true, &pic_[4]), show_.Draw(cmd, spare_, j, false, &copy), show_.Draw(cmd, spare_, j, true, &marks);
      return show_.Draw(cmd, spare_, other, true, &drawn);
    }
    if (group == 3) {
      run("fi v nothing", nothing_p_, {tile_}, {spare_tile_[0]});
      run("fi v nothing, eight", nothing_p_, {tile_}, {spare_tile_[0]}, 8);
      run("fi v search", step_p_[1], {z_[now_], luma_[s], luma_[o], search_[o], z_[then_]}, {spare_tile_[0]});
      run("fi v search, late", late_p_, {z_[now_], luma_[s], luma_[o], search_[o], z_[then_]}, {spare_tile_[0]});
      run("fi v search, late and few", few_p_, {z_[now_], luma_[s], luma_[o], search_[o], z_[then_]}, {spare_tile_[0]});
    } else if (group == 4) {
      run("fi v reach", step_p_[6], {tile_, far_}, {spare_tile_[0]});
      run("fi v reach, slim", slim_p_, {tile_, far_}, {spare_tile_[0]});
      run("fi v half", step_p_[4], {hz_, object_[s]}, {spare_half_c_});
      run("fi v tile", step_p_[5], {half_[s]}, {spare_tile_[0], spare_tile_[1]});
      id<MTLComputeCommandEncoder> e = TimedCompute(cmd, "fi v half and tile");
      [e setBytes:&made_.p length:sizeof made_.p atIndex:0];
      [e setComputePipelineState:halftile_p_];
      [e setThreadgroupMemoryLength:208 atIndex:0];
      [e setTexture:hz_ atIndex:0], [e setTexture:object_[s] atIndex:1], [e setTexture:spare_half_c_ atIndex:8], [e setTexture:spare_tile_[0] atIndex:9], [e setTexture:spare_tile_[1] atIndex:10];
      [e dispatchThreadgroups:MTLSizeMake(tile_.width, tile_.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
      [e endEncoding];
    } else if (group == 5) {
      auto with = [&](const char* name, MTLDispatchType type) {
        id<MTLComputeCommandEncoder> e = TimedCompute(cmd, name, type);
        [e setBytes:&made_.p length:sizeof made_.p atIndex:0];
        [e setBuffer:work_ offset:0 atIndex:1], [e setBuffer:list_[0] offset:0 atIndex:2], [e setBuffer:list_[1] offset:0 atIndex:3];
        return e;
      };
      id<MTLComputeCommandEncoder> e = with("fi v begin", MTLDispatchTypeSerial);
      [e setComputePipelineState:nine_p_[0]];
      [e setTexture:hist_[now_] atIndex:0], [e setTexture:depth atIndex:1], [e setTexture:luma_[o] atIndex:2], [e setTexture:search_[o] atIndex:3], [e setTexture:z_[then_] atIndex:4];
      [e setTexture:spare_luma_ atIndex:8], [e setTexture:spare_z_ atIndex:9], [e setTexture:spare_hz_ atIndex:10], [e setTexture:spare_tile_[0] atIndex:11];
      [e dispatchThreadgroups:MTLSizeMake(tile_.width / 2, tile_.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 4, 1)];
      [e endEncoding];
      e = with("fi v lists", MTLDispatchTypeConcurrent);
      for (int i = 0; i < 2; i++) {
        [e setComputePipelineState:nine_p_[1 + i]];
        [e setTexture:z_[now_] atIndex:0], [e setTexture:luma_[s] atIndex:1], [e setTexture:luma_[o] atIndex:2], [e setTexture:search_[o] atIndex:3], [e setTexture:z_[then_] atIndex:4], [e setTexture:spare_tile_[0] atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(i ? 80 : 40, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];  // (an indirect one crashes in the driver here)
      }
      [e endEncoding];
      e = with("fi v reach and reset", MTLDispatchTypeSerial);
      [e setComputePipelineState:nine_p_[3]];
      [e setTexture:tile_ atIndex:0], [e setTexture:far_ atIndex:1], [e setTexture:spare_tile_[1] atIndex:8];
      [e dispatchThreads:MTLSizeMake(tile_.width, tile_.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
      [e endEncoding];
    } else {
      draw("fi v drawn search", 0, {z_[now_], luma_[s], luma_[o], search_[o], z_[then_]}, drawn_tile_[0]);
      draw("fi v drawn agree", 1, {search_[s]}, drawn_tile_[0]);
      draw("fi v drawn object", 2, {z_[now_], luma_[s], luma_[o], agree_[s], z_[then_]}, spare_object_);
      draw("fi v drawn half", 3, {hz_, object_[s]}, spare_half_);
      draw("fi v drawn tile", 4, {half_[s]}, drawn_tile_[0], drawn_tile_[1]);
      draw("fi v drawn reach", 5, {tile_, far_}, drawn_tile_[0]);
    }
  }

 private:
  std::atomic<bool> running_{false};
  bool trials_ = false;
  std::atomic<bool> ready_{false};
  int s_ = 0, now_ = 0, then_ = 0;
  FiShow::Set pic_[5];
  int group_ = -1, only_ = -1;
  id<MTLBuffer> work_ = nil, list_[2] = {};
  id<MTLTexture> spare_luma_ = nil, spare_z_ = nil, spare_hz_ = nil, spare_half_c_ = nil;
  id<MTLComputePipelineState> few_p_ = nil, late_p_ = nil, slim_p_ = nil, nothing_p_ = nil, halftile_p_ = nil, nine_p_[4] = {};
  id<MTLRenderPipelineState> drawn_p_[6] = {};
  id<MTLTexture> spare_ = nil, spare_tile_[2] = {}, spare_object_ = nil, spare_half_ = nil, drawn_tile_[2] = {};

  void Plan() {
    planned_ = true;
    on_now_ = (turn_ < 30 || (frame_ / uint64_t(turn_)) % 2 == 1) && show_.guard.Allowed();
  }
  FiShow::Job Of(id<MTLTexture> real, uint64_t serial, double called) const {
    FiShow::Job s;
    s.real = real, s.serial = serial, s.called = called;
    if (fresh_ && with_) s.made = made_, s.with = true;
    s.turn = at_;
    s.half_rate = !on_;  // as "Even frame timing" shows them without this
    s.mark = mark_ ? (on_ ? 2 : 1) : 0;
    return s;
  }
  int turn_ = -1;
  bool split_ = false;
  bool mark_ = false, failed_ = false, have_ = false, planned_ = false, on_now_ = false, kept_ = false;  // recording thread
  uint64_t frame_ = 0, k_ = 0;  // frames; those with the generation on
  double last_ = 0;
  // Written every frame and read when the made picture is drawn, after the frame: two of each, three of what the frame after this one reads too.
  id<MTLTexture> body_ = nil;  // the player's car as one stiff body (fi_body_cs)
  id<MTLComputePipelineState> body_p_ = nil;
  id<MTLTexture> hist_[3] = {}, z_[3] = {}, luma_[2] = {}, search_[2] = {}, agree_[2] = {}, object_[2] = {}, half_[2] = {}, reach_[2] = {}, tile_ = nil, far_ = nil, hz_ = nil, two_ = nil;
  id<MTLComputePipelineState> step_p_[8] = {};
  id<MTLRenderPipelineState> sharpen_p_[2] = {}, taa_p_[2] = {};
  std::string msl_;
  int early_ = 0;
  bool was_early_ = false;
  FiShow show_;
  const float edges_ = [] { const char* e = std::getenv("RECOMP_FI_EDGE"); return e ? float(std::atof(e)) : 0.0f; }();  // version 22: what only the older picture shows (2: by turns of 64 frames)
  FiMade made_;  // encoding thread
  bool with_ = false, fresh_ = false, on_ = false;
  int at_ = 0;
};

}  // namespace recomp::gfx
