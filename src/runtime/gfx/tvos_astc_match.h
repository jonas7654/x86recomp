#pragma once
// Diagnostic only. Match validated, full, single-write DXT chains without
// retaining guest pointers or decoding/compressing on the upload thread.
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>

namespace recomp::gfx {
struct TvAstcKeys {
  using Hash = std::array<uint8_t, 32>;
  struct Item {
    char fmt[4];
    uint32_t w, h, levels;
    Hash key;
    Hash mip[11];
  };
  Item items[8]{};
  uint32_t count = 0;
  Hash pack{};

  bool Parse(const uint8_t* bytes, size_t size) {
    count = 0;
    if (size < 72 || size > 4096 || std::memcmp(bytes,"LPK1",4)) return false;
    Hash check;
    CC_SHA256(bytes, CC_LONG(size-32), check.data());
    if (std::memcmp(check.data(),bytes+size-32,32)) return false;
    uint32_t n;
    std::memcpy(&n,bytes+4,4);
    if (n == 0 || n > 8) return false;
    size_t off = 8, end = size-64;
    for (unsigned i = 0; i < n; ++i) {
      if (end-off < 48) return false;
      auto& it = items[i];
      std::memcpy(it.fmt,bytes+off,4);
      std::memcpy(&it.w,bytes+off+4,4);
      std::memcpy(&it.h,bytes+off+8,4);
      std::memcpy(&it.levels,bytes+off+12,4);
      std::memcpy(it.key.data(),bytes+off+16,32);
      off += 48;
      if (!it.w || !it.h || it.w > 1024 || it.h > 1024 || !it.levels || it.levels > 11 ||
          !(std::max(it.w,it.h) >> (it.levels-1)) || end-off < it.levels*32) return false;
      std::memcpy(it.mip,bytes+off,it.levels*32);
      off += it.levels*32;
    }
    if (off != end) return false;
    std::memcpy(pack.data(),bytes+end,32);
    count = n;
    return true;
  }
  void Load() {
    const char* mode = std::getenv("GTAIV_TV_ASTC_MATCH");
    const char* home = std::getenv("HOME");
    if (!mode || std::strcmp(mode,"1") || !home) return;
    FILE* fp = std::fopen((std::string(home)+"/Library/Caches/probe.keys").c_str(),"rb");
    if (!fp) return;
    uint8_t buf[4097];
    size_t n = std::fread(buf,1,sizeof buf,fp);
    if (!std::ferror(fp)) Parse(buf,n);
    std::fclose(fp);
  }
  // Only for the DXT1/3/5 variants. 'mask' survives out-of-order mips;
  // the caller rejects repeat/partial writes and tracks completeness.
  uint8_t Filter(uint8_t mask, const char* fmt, unsigned w, unsigned h, unsigned levels,
                 unsigned level, const uint8_t* data, unsigned pitch) const {
    if (!mask || !fmt || !data || level >= levels || levels > 11) return 0;
    const unsigned row = ((std::max(1u,w >> level)+3)/4) * (fmt[3]=='1' ? 8 : 16);
    const unsigned rows = (std::max(1u,h >> level)+3)/4;
    if (pitch < row) return 0;
    uint8_t remaining = 0;
    bool hashed = false;
    Hash hash;
    for (unsigned i=0; i<count; ++i) {
      const auto& it = items[i];
      if (!(mask & (1u<<i)) || w != it.w || h != it.h || levels != it.levels || std::memcmp(fmt,it.fmt,4)) continue;
      if (!hashed) {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        for (unsigned r=0; r<rows; ++r) CC_SHA256_Update(&ctx,data+size_t(r)*pitch,row);
        CC_SHA256_Final(hash.data(),&ctx);
        hashed = true;
      }
      if (hash == it.mip[level]) remaining |= uint8_t(1u<<i);
    }
    return remaining;
  }
};
}  // namespace recomp::gfx
