#pragma once
#import <Metal/Metal.h>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include "runtime/gfx/device.h"
#include "runtime/gfx/tvos_astc_match.h"

namespace recomp::gfx {
// Validate the bounded trial at startup, retaining only an index. Reload
// matched ranges with pread, not mmap: tvOS can purge files between draws.
// A live texture owns its DXT recovery bytes independently of the files.
class TvAstcCache {
 public:
  using Hash = TvAstcKeys::Hash;
  static constexpr size_t kLimit = 4 * 1024 * 1024;
  struct Record {
    Format fmt = Format::Unknown;
    unsigned w, h, levels;
    size_t astc, dxt;
    size_t astcSize = 0, dxtSize = 0;
    Hash astcHash{}, dxtHash{};
  };
  bool Ready() const { return count_ != 0; }
  bool Load(NSString* dir, const TvAstcKeys& keys) {
    if (!dir || !keys.count || Ready()) return false;
    @autoreleasepool {
      NSString* a = [dir stringByAppendingPathComponent:@"probe.lpa4"];
      NSString* d = [dir stringByAppendingPathComponent:@"probe.dxt"];
      if (!Validate(Read(a,0,0), Read(d,0,0), keys)) return false;
      astcPath_ = a;
      dxtPath_ = d;
      return true;
    }
  }
  // Payload accounting excludes Metal storage, the fixed index, and temporary reads.
  size_t RecoveryBytes(unsigned i) const { return i < count_ ? records_[i].dxtSize : 0; }
 private:
  static NSData* Read(NSString* path, size_t offset, size_t length) {
    if (!path) return nil;
    int fd = open(path.fileSystemRepresentation,O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return nil;
    struct Close { int fd; ~Close() { close(fd); } } closer{fd};
    struct stat st{};
    if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size <= 0 || size_t(st.st_size) > kLimit) return nil;
    if (!length) length = size_t(st.st_size);
    if (offset >= size_t(st.st_size) || length > size_t(st.st_size)-offset) return nil;
    NSMutableData* data = [[NSMutableData alloc] initWithLength:length];
    if (!data) return nil;
    size_t done = 0;
    while (done < length) {
      ssize_t n = pread(fd,static_cast<uint8_t*>(data.mutableBytes)+done,length-done,offset+done);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) return nil;
      done += size_t(n);
    }
    return data;
  }
  static bool Check(NSData* data, size_t size, const Hash& expected) {
    if (!size || data.length != size) return false;
    Hash got;
    CC_SHA256(data.bytes,CC_LONG(size),got.data());
    return got == expected;
  }
 public:
  bool Validate(NSData* blocks, NSData* originals, const TvAstcKeys& keys) {
    if (Ready() || !keys.count || keys.count > 8 || blocks.length < 40 || !originals.length ||
        blocks.length > kLimit || originals.length > kLimit) return false;
    const auto* a = static_cast<const uint8_t*>(blocks.bytes);
    const auto* d = static_cast<const uint8_t*>(originals.bytes);
    const size_t end = blocks.length-32;
    Hash hash;
    CC_SHA256(a, CC_LONG(end), hash.data());
    if (hash != keys.pack || std::memcmp(a+end,hash.data(),32) || std::memcmp(a,"LPA4",4) ||
        std::memcmp(a+4,&keys.count,4)) return false;
    size_t pos = 8, src = 0;
    for (unsigned i = 0; i < keys.count; ++i) {
      const auto& key = keys.items[i];
      if (end-pos < 48 || std::memcmp(a+pos,key.fmt,4) || std::memcmp(a+pos+4,&key.w,4) ||
          std::memcmp(a+pos+8,&key.h,4) || std::memcmp(a+pos+12,&key.levels,4) ||
          std::memcmp(a+pos+16,key.key.data(),32)) return false;
      Format fmt = !std::memcmp(key.fmt,"DXT1",4) ? Format::DXT1 :
                   !std::memcmp(key.fmt,"DXT3",4) ? Format::DXT3 :
                   !std::memcmp(key.fmt,"DXT5",4) ? Format::DXT5 : Format::Unknown;
      if (fmt == Format::Unknown || key.levels > 11 || !key.levels || !key.w || !key.h ||
          key.w > 1024 || key.h > 1024 || !(std::max(key.w,key.h) >> (key.levels-1))) return false;
      CC_SHA256_CTX chain;
      CC_SHA256_Init(&chain);
      CC_SHA256_Update(&chain,a+pos,16);
      pos += 48;
      records_[i] = {fmt,key.w,key.h,key.levels,pos,src};
      for (unsigned m=0; m<key.levels; ++m) {
        unsigned w = std::max(1u,key.w>>m), h = std::max(1u,key.h>>m);
        unsigned n = RowPitch(fmt,w)*RowCount(fmt,h);
        if (n > originals.length-src) return false;
        CC_SHA256(d+src,n,hash.data());
        if (hash != key.mip[m]) return false;
        CC_SHA256_Update(&chain,d+src,n);
        src += n;
        pos += 16*((w+3)/4)*((h+3)/4);
        if (pos > end) return false;
      }
      CC_SHA256_Final(hash.data(),&chain);
      if (hash != key.key) return false;
      auto& r = records_[i];
      r.astcSize = pos-r.astc;
      r.dxtSize = src-r.dxt;
      CC_SHA256(a+r.astc,CC_LONG(r.astcSize),r.astcHash.data());
      CC_SHA256(d+r.dxt,CC_LONG(r.dxtSize),r.dxtHash.data());
    }
    if (pos != end || src != originals.length) return false;
    count_ = keys.count;
    return true;
  }

  // No substitution unless both ranges still match the validated snapshot.
  id<MTLTexture> Prepare(id<MTLDevice> dev, unsigned index, NSData* __strong& recovery) const {
    recovery = nil;
    if (index >= count_) return nil;
    const auto& r = records_[index];
    @autoreleasepool {
      NSData* blocks = Read(astcPath_,r.astc,r.astcSize);
      if (!Check(blocks,r.astcSize,r.astcHash)) return nil;
      NSData* source = Read(dxtPath_,r.dxt,r.dxtSize);
      if (!Check(source,r.dxtSize,r.dxtHash)) return nil;
      id<MTLTexture> tex = Make(dev,r,false,blocks);
      if (tex) recovery = source;
      return tex;
    }
  }
  id<MTLTexture> Restore(id<MTLDevice> dev, unsigned index, NSData* recovery) const {
    if (index >= count_) return nil;
    const auto& r = records_[index];
    if (!Check(recovery,r.dxtSize,r.dxtHash)) return nil;
    return Make(dev,r,true,recovery);
  }
 private:
  // Build fresh storage. Never modify a texture referenced by a pending draw.
  static id<MTLTexture> Make(id<MTLDevice> dev, const Record& r, bool restore, NSData* data) {
    auto pf = restore ? MTLPixelFormatBGRA8Unorm : MTLPixelFormatASTC_4x4_LDR;
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:r.w height:r.h mipmapped:r.levels>1];
    desc.mipmapLevelCount = r.levels;
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
    if (!tex) return nil;
    const auto* src = static_cast<const uint8_t*>(data.bytes);
    for (unsigned m=0; m<r.levels; ++m) {
      unsigned w = std::max(1u,r.w>>m), h = std::max(1u,r.h>>m);
      if (restore) {
        // Bounded scratch, avoid a second full decoded allocation on a rewrite.
        uint32_t strip[4*1024];
        unsigned pitch = RowPitch(r.fmt,w);
        for (unsigned y=0; y<h; y+=4) {
          unsigned rows = std::min(h-y,4u);
          DecodeDxt(src,pitch,r.fmt,w,rows,strip);
          [tex replaceRegion:MTLRegionMake2D(0,y,w,rows) mipmapLevel:m withBytes:strip bytesPerRow:w*4];
          src += pitch;
        }
      } else {
        unsigned row = 16*((w+3)/4);
        [tex replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:m withBytes:src bytesPerRow:row];
        src += row*((h+3)/4);
      }
    }
    return tex;
  }
 private:
  Record records_[8]{};
  NSString* astcPath_ = nil;
  NSString* dxtPath_ = nil;
  uint32_t count_ = 0;
};
} // namespace recomp::gfx
