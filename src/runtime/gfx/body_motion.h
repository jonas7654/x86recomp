#pragma once
// Where the things that move by themselves were in the last picture, from the
// matrices they are drawn with. A draw's vertices go through one matrix from
// their own space to clip space (hlsl::Program::position_matrix), those of a
// skinned draw through one of a palette before it (hlsl::Program::
// rel_const_base: three registers a bone, D3D's 4x3 columns). Together with
// the same draw's matrix of the frame before it gives the last place of every
// point it draws. Where that is what the camera's own motion gives, the thing
// stands still. Where not, it moves by itself: a car, a wheel, an arm.
//
// Note takes each draw of the scene. Settle, once a frame, finds what moves
// and hands over up to kBodies of them, each with a box around its vertices: a
// part that goes along with a larger thing (a door, a driver) counts as that
// thing. Where the places do not do, what costs least in the picture goes
// without one: a hand goes with its forearm then, a far walker's legs with the
// trunk. Left out is what is new, or drawn from other buffers than before: its
// last place is not known; and what has not been measured yet (a draw's
// vertices are looked through once: a skinned one's when it first comes, for
// which bones there are and what each of them carries, the others' when the
// thing was seen moving).
//
// The matrices are a game's floats, with a world's large numbers in them.
// Their depth is no use for going back to the scene (the near plane is a
// ten-thousandth of those numbers): places come from x, y and w alone, in
// metres around the camera, along the world's axes.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

namespace recomp::gfx {

class BodyMotion {
 public:
  static constexpr int kBodies = 256;
  static constexpr int kAcross = 64, kDown = 36;  // the picture's tiles
  static constexpr int kList = 12284;             // bodies in all tiles together
  // `m`: from metres around the camera to the last picture's x, y and w; its
  // z over w is one less the depth there. `box`: a point (x, y, z, 1) lies in
  // it where its product with each of the three is between -1 and 1.
  struct Body {
    float m[16];
    float box[3][4];
  };
  // `near`: from this picture (x and y from -1 to 1, the depth as stored, 1)
  // to metres around the camera, times w. The smaller bodies come first: a
  // point is of the first whose box it lies in. Those whose box may show in
  // tile t: list[start[t]] to list[start[t + 1] - 1].
  struct Found {
    float near[16];
    uint16_t start[kDown * kAcross + 2];
    uint8_t list[kList];
    int count, pad[3];
    Body body[kBodies];
  };
  // A draw's vertices from its first on. Their positions: three floats each,
  // `stride` bytes apart. Of a skinned draw also each vertex's bones (four
  // bytes; `bgra`: a D3DCOLOR's, its first lane the third byte) and how much
  // it follows them (none: the first alone), and the palette.
  struct Points {
    const uint8_t* at = nullptr;
    uint32_t stride = 0, count = 0;
    const float (*palette)[4] = nullptr;
    uint32_t bones = 0;  // how many the palette has room for
    const uint8_t *bone = nullptr, *weight = nullptr;
    uint32_t bone_stride = 0, weight_stride = 0;
    bool bone_bgra = false, weight_bgra = false;
  };
  struct Thing {
    float m[4][4];         // its own space to clip space (rows, D3D's row vectors)
    float home[4];         // the draw's middle, the same for all of its bones
    uint32_t first, keys;  // its draws, in keys()
    uint32_t part, nth;    // a bone: parts_[part - 1], its draw's nth; else 0
    bool moves;            // since the frame before
  };

  // A draw of the scene: `key` tells it from the others (its buffers and what
  // it takes from them), `m` is its matrix.
  void Note(uint64_t key, const float (*m)[4], const Points& points) {
    // Its middle far away, behind or far beside the picture: not kept.
    const float w = m[3][3];
    if (!(w > -kBeside && w < kFar && std::fabs(m[3][0]) < std::fabs(w) + kBeside &&
          std::fabs(m[3][1]) < std::fabs(w) + kBeside))
      return;
    if (points.palette) return NoteBones(key, m, points);
    if (!wanted_.empty()) Measure(key, points);
    if (now_.things.empty() || now_.things.back().part || std::memcmp(now_.things.back().m, m, sizeof(float) * 16)) {
      if (now_.things.size() >= kThings) return;
      Thing t = {};
      std::memcpy(t.m, m, sizeof t.m);
      std::memcpy(t.home, m[3], sizeof t.home);
      t.first = uint32_t(now_.keys.size());
      now_.things.push_back(t);
    }
    now_.keys.push_back(key);
    now_.things.back().keys++;
  }

  // What moves. `vp`, `last`: the camera (world to clip space) now and in the
  // last picture; `a`, `b`: a point's depth is a - b / w; `reversed`: the
  // depth is stored as one less it.
  void Settle(const double* vp, const double* last, double a, double b, bool reversed, Found* f) {
    std::memset(f, 0, offsetof(Found, body));
    Eye now, then;
    if (!now.Take(vp) || !then.Take(last) || !(b > 0)) return;
    const double* q = now.back;
    const double rows[16] = {q[0], q[1], q[2], 0,  //
                             q[3], q[4], q[5], 0,  //
                             0,    0,    0,    (reversed ? 1 : -1) / b,
                             q[6], q[7], q[8], (reversed ? a - 1 : a) / b};
    for (int i = 0; i < 16; i++) f->near[i] = float(rows[i]);
    Index();
    small_.clear(), large_.clear(), homes_.clear();
    wanted_.clear();  // (measured by now, or gone)
    // The farther out in the world, the more a matrix of floats is rounded: seldom by more than this.
    double still[3], world = 0;
    for (int k = 0; k < 3; k++) still[k] = now.at[k] - then.at[k], world = std::max(world, std::fabs(now.at[k]));
    round_ = 3e-7 * world;
    const Thing* draw = nullptr;  // the last draw's first bone, a frame ago
    for (Thing& t : now_.things) {
      Moving v;
      const Thing* was = nullptr;
      if (!t.nth) {
        double at[3];
        now.Middle(t.home, at);
        draw = was = Before(t, at, still, then);
      } else if (draw && size_t(draw - last_.things.data()) + t.nth < last_.things.size()) {
        was = draw + t.nth;
        if (last_.keys[was->first] != now_.keys[t.first]) was = nullptr;
      }
      if (!was) continue;
      now.Place(t.m, v.now);
      then.Place(was->m, v.then);
      // A thing far away may be moved in every other frame only: it stays for one frame more, or what it leaves in the
      // next one would not be known for that.
      t.moves = !Still(v, still);
      if (!t.moves && !was->moves) continue;
      if (!Go(&v) || !Box(t, &v)) continue;
      v.whole = t.part ? Home(t) : 0;
      Add(v);
    }
    Choose(now, still);
    for (const Seen& s : seen_) {
      const Moving& v = *s.v;
      Body& out = f->body[f->count++];
      for (int r = 0; r < 4; r++) {
        double p[3];  // x, y, w
        Times(v.go + r * 3, then.to, p);
        out.m[r * 4] = float(p[0]), out.m[r * 4 + 1] = float(p[1]), out.m[r * 4 + 3] = float(p[2]);
        out.m[r * 4 + 2] = float((1 - a) * p[2] + (r == 3 ? b : 0));
      }
      // Metres around the camera to its own space, there its box to -1..1.
      double at[3];
      Times(v.now + 9, v.in, at);
      for (int k = 0; k < 3; k++) {
        const double half = std::max((v.hi[k] - v.lo[k]) * 0.5, 1e-6), mid = (v.hi[k] + v.lo[k]) * 0.5;
        for (int i = 0; i < 3; i++) out.box[k][i] = float(v.in[i * 3 + k] / half);
        out.box[k][3] = float((-at[k] - mid) / half);
      }
    }
    // How many show in each tile, then which. Where they are more than the list holds, the largest go.
    int all = 0;
    for (int n = 0; n < f->count; n++) {
      const Moving& v = *seen_[size_t(n)].v;
      for (int y = v.top; y < v.bottom; y++) all += std::max(v.to[y] - v.from[y], 0);
      if (all > kList) f->count = n;
      for (int y = v.top; y < v.bottom && n < f->count; y++)
        for (int x = v.from[y]; x < v.to[y]; x++) f->start[y * kAcross + x + 2]++;
    }
    for (int t = 2; t < kDown * kAcross + 2; t++) f->start[t] = uint16_t(f->start[t] + f->start[t - 1]);
    for (int n = 0; n < f->count; n++) {
      const Moving& v = *seen_[size_t(n)].v;
      for (int y = v.top; y < v.bottom; y++)
        for (int x = v.from[y]; x < v.to[y]; x++) f->list[f->start[y * kAcross + x + 1]++] = uint8_t(n);
    }
  }

  // The frame is over: its things are the last picture's.
  void EndFrame() {
    std::swap(now_, last_);
    now_.things.clear(), now_.keys.clear();
    indexed_ = false;
    left_ = kLook;
    if (parts_.size() > kMeasured) parts_.clear(), skin_.clear();  // (no thing of a frame refers to them now)
  }
  const std::vector<Thing>& things() const { return now_.things; }
  const std::vector<uint64_t>& keys() const { return now_.keys; }
  size_t measured() const { return box_.size() + skin_.size(); }

 private:
  static constexpr size_t kThings = 4096, kMeasured = 8192;
  static constexpr float kFar = 150.0f, kBeside = 8.0f;  // metres
  static constexpr double kNear = 0.25;                  // in front of the camera
  static constexpr double kReach = 5.0;                  // how far a part's middle may be from its thing's
  static constexpr double kStep = 4.0;                   // the farthest a thing gets in a frame
  static constexpr double kLargest = 40.0;               // what is larger is no thing (a sky)
  static constexpr double kLarge = 1.5;                  // what is larger is asked about by every part
  static constexpr size_t kLast = 16;                    // of the smaller ones the last so many
  static constexpr float kLimbs = 60.0f;                 // farther away a draw's main bone alone
  static constexpr double kSmall = 0.004;                // of its distance: a limb that small goes with the next one
  static constexpr double kWorst = 0.002;                // radians, three pixels: farther off is no worse to see
  static constexpr uint32_t kBones = 16;                 // of a draw, those that carry the most
  static constexpr uint32_t kLook = 12000;               // vertices looked through in a frame

  static double Dot(const double* v) { return v[0] * v[0] + v[1] * v[1] + v[2] * v[2]; }
  // o = v * m, m of three rows.
  static void Times(const double* v, const double* m, double* o) {
    for (int k = 0; k < 3; k++) o[k] = v[0] * m[k] + v[1] * m[3 + k] + v[2] * m[6 + k];
  }
  static bool Invert(const double* m, double* o) {
    const double c0 = m[4] * m[8] - m[5] * m[7], c1 = m[5] * m[6] - m[3] * m[8], c2 = m[3] * m[7] - m[4] * m[6];
    const double det = m[0] * c0 + m[1] * c1 + m[2] * c2;
    if (!(std::fabs(det) > 1e-12)) return false;
    const double s = 1.0 / det;
    o[0] = c0 * s, o[1] = (m[2] * m[7] - m[1] * m[8]) * s, o[2] = (m[1] * m[5] - m[2] * m[4]) * s;
    o[3] = c1 * s, o[4] = (m[0] * m[8] - m[2] * m[6]) * s, o[5] = (m[2] * m[3] - m[0] * m[5]) * s;
    o[6] = c2 * s, o[7] = (m[1] * m[6] - m[0] * m[7]) * s, o[8] = (m[0] * m[4] - m[1] * m[3]) * s;
    return true;
  }
  // A camera: from metres around it to x, y and w, and back; its own place.
  struct Eye {
    double to[9], back[9], at[3];
    bool Take(const double* vp) {
      for (int r = 0; r < 3; r++) to[r * 3] = vp[r * 4], to[r * 3 + 1] = vp[r * 4 + 1], to[r * 3 + 2] = vp[r * 4 + 3];
      if (!Invert(to, back)) return false;
      const double v[3] = {-vp[12], -vp[13], -vp[15]};
      Times(v, back, at);
      return true;
    }
    // A thing's three axes and its middle, in metres around the camera.
    void Place(const float (*m)[4], double* o) const {
      for (int r = 0; r < 4; r++) Middle(m[r], o + r * 3);
    }
    void Middle(const float* row, double* o) const {
      const double v[3] = {row[0], row[1], row[3]};
      Times(v, back, o);
    }
  };
  struct Moving {
    double now[12], then[12];  // its axes and its middle around the camera, now and then
    double in[9];              // its axes' inverse, now
    double go[12];             // metres around the camera now to metres around it then
    double lo[3], hi[3];       // its box, in its own space
    double mid[3], was[3];     // the middle of what it was measured by, now and then
    double size;               // its box from corner to corner, metres
    uint32_t whole;            // the same for all parts of one car or person; 0: a thing by itself
    uint8_t top, bottom, from[kDown], to[kDown];  // the tiles its box may show in: of the rows from top, from which on
  };

  // Whether the thing stands still, as closely as its matrix tells and to a fiftieth of a pixel: its middle, and a
  // metre along its axes. A still picture is that of twenty frames: a person who only breathes, a quarter of a pixel a
  // frame, and counts as still is five pixels behind.
  bool Still(const Moving& v, const double* still) const {
    const double most = 1e-5 * std::sqrt(Dot(v.now + 9)) + round_ + 1e-5;
    for (int k = 0; k < 3; k++)
      if (!(std::fabs(v.then[9 + k] - v.now[9 + k] - still[k]) < most)) return false;
    for (int i = 0; i < 9; i++)
      if (!(std::fabs(v.then[i] - v.now[i]) < most)) return false;
    return true;
  }
  // `go` from the two places.
  static bool Go(Moving* v) {
    double away[3];
    if (!Invert(v->now, v->in)) return false;
    for (int r = 0; r < 3; r++) Times(v->in + r * 3, v->then, v->go + r * 3);
    Times(v->now + 9, v->go, away);
    for (int k = 0; k < 3; k++) v->go[9 + k] = v->then[9 + k] - away[k];
    return true;
  }

  // ---- which of them are handed over
  struct Seen {
    Moving* v;
    uint32_t whole;
    float size, cost;
    int host;  // whose motion fits it best: the place in seen_ of a larger part of the same whole; -1: the camera's
    bool gone;
  };
  // Which car or person a part is of: its draws come one after another and have one middle.
  uint32_t Home(const Thing& t) {
    for (size_t n = homes_.size(), i = n; i-- > n - std::min(n, kLast);)
      if (!std::memcmp(homes_[i].home, t.home, sizeof t.home)) return uint32_t(i + 1);
    homes_.push_back(t);
    return uint32_t(homes_.size());
  }
  // How far the middle of `a` is from where `go` takes it, metres.
  static double Off(const Moving& a, const double* go) {
    double p[3];
    Times(a.mid, go, p);
    for (int k = 0; k < 3; k++) p[k] += go[9 + k] - a.was[k];
    return std::sqrt(Dot(p));
  }
  // From all that moves: seen_, what is handed over, the smallest first.
  void Choose(const Eye& eye, const double* still) {
    const double stay[12] = {1, 0, 0, 0, 1, 0, 0, 0, 1, still[0], still[1], still[2]};
    seen_.clear();
    uint32_t alone = uint32_t(homes_.size());
    for (std::vector<Moving>* list : {&large_, &small_})
      for (Moving& v : *list)
        if (InView(eye, v)) seen_.push_back({&v, v.whole ? v.whole : ++alone, float(v.size), 0, -1, false});
    std::sort(seen_.begin(), seen_.end(), [](const Seen& x, const Seen& y) {
      return x.whole != y.whole ? x.whole < y.whole : x.size < y.size;
    });
    // What goes without a place of its own costs its size in the picture, squared, times how far off it is then: by the
    // difference to its host's motion, or by all of its own.
    int left = 0;
    for (size_t i = 0; i < seen_.size(); i++) {
      Seen& s = seen_[i];
      const double away = std::max(std::sqrt(Dot(s.v->mid)), 0.5), looks = s.size / away;
      double off = Off(*s.v, stay);
      for (size_t j = i + 1; j < seen_.size() && seen_[j].whole == s.whole; j++)
        if (const double o = Off(*s.v, seen_[j].v->go); o < off) off = o, s.host = int(j);
      s.cost = float(looks * looks * std::min(off / away, kWorst));
      s.gone = s.host >= 0 && looks < kSmall;
      left += !s.gone;
    }
    if (left > kBodies) {
      order_.clear();
      for (size_t i = 0; i < seen_.size(); i++)
        if (!seen_[i].gone) order_.push_back(int(i));
      std::nth_element(order_.begin(), order_.begin() + (left - kBodies), order_.end(),
                       [&](int x, int y) { return seen_[size_t(x)].cost < seen_[size_t(y)].cost; });
      for (int k = 0; k < left - kBodies; k++) seen_[size_t(order_[size_t(k)])].gone = true;
    }
    for (Seen& s : seen_) {  // (the smaller first: a hand to its forearm, both to the arm)
      if (!s.gone || s.host < 0) continue;
      Seen& h = seen_[size_t(s.host)];
      Around(h.v, *s.v);
      h.size = float(h.v->size);
    }
    for (Seen& s : seen_) s.gone = s.gone || !See(eye, s.v);
    seen_.erase(std::remove_if(seen_.begin(), seen_.end(), [](const Seen& s) { return s.gone; }), seen_.end());
    std::sort(seen_.begin(), seen_.end(), [](const Seen& x, const Seen& y) { return x.size < y.size; });
  }

  // ---- the boxes
  struct Extent {
    float lo[3], hi[3];
    void Clear() {
      for (int k = 0; k < 3; k++) lo[k] = 1e30f, hi[k] = -1e30f;
    }
    void Take(const float* v) {
      for (int k = 0; k < 3; k++) lo[k] = std::min(lo[k], v[k]), hi[k] = std::max(hi[k], v[k]);
    }
  };
  // The box around all its draws; false as long as none of them has been measured (then they are, in the next frame).
  bool Box(const Thing& t, Moving* v) {
    Extent all;
    all.Clear();
    if (t.part) all = parts_[t.part - 1].box;
    for (uint32_t i = 0; !t.part && i < t.keys; i++) {
      const uint64_t key = now_.keys[t.first + i];
      const auto e = box_.find(key);
      if (e != box_.end()) {
        all.Take(e->second.lo), all.Take(e->second.hi);
      } else if (std::find(wanted_.begin(), wanted_.end(), key) == wanted_.end() && wanted_.size() < 256) {
        wanted_.push_back(key);
      }
    }
    if (!(all.lo[0] <= all.hi[0])) return false;
    double mid[3];
    for (int k = 0; k < 3; k++) mid[k] = (double(all.lo[k]) + all.hi[k]) * 0.5;
    Times(mid, v->now, v->mid);
    Times(mid, v->then, v->was);
    for (int k = 0; k < 3; k++) v->mid[k] += v->now[9 + k], v->was[k] += v->then[9 + k];
    // A pixel's place is known to about a pixel: so much larger than what is in it.
    const double more = 0.01 + 0.001 * std::sqrt(Dot(v->mid));
    for (int k = 0; k < 3; k++) {
      const double round = more / std::max(std::sqrt(Dot(v->now + k * 3)), 1e-6);
      v->lo[k] = all.lo[k] - round, v->hi[k] = all.hi[k] + round;
    }
    v->size = Size(*v);
    return v->size < kLargest;
  }
  static double Size(const Moving& v) {
    double sum = 0;
    for (int k = 0; k < 3; k++) sum += (v.hi[k] - v.lo[k]) * (v.hi[k] - v.lo[k]) * Dot(v.now + k * 3);
    return std::sqrt(sum);
  }
  void Measure(uint64_t key, const Points& p) {
    const auto w = std::find(wanted_.begin(), wanted_.end(), key);
    if (w == wanted_.end()) return;
    *w = wanted_.back();
    wanted_.pop_back();
    if (box_.size() >= kMeasured) box_.clear();
    Extent e;
    e.Clear();
    for (uint32_t i = 0; p.at && i < p.count; i++) {
      float v[3];
      std::memcpy(v, p.at + size_t(i) * p.stride, sizeof v);
      e.Take(v);
    }
    box_[key] = e;
  }
  // `b`'s box also around `a`'s.
  static void Around(Moving* b, const Moving& a) {
    for (int c = 0; c < 8; c++) {
      double p[3], o[3];
      const double v[3] = {c & 1 ? a.hi[0] : a.lo[0], c & 2 ? a.hi[1] : a.lo[1], c & 4 ? a.hi[2] : a.lo[2]};
      Times(v, a.now, p);
      for (int k = 0; k < 3; k++) p[k] += a.now[9 + k] - b->now[9 + k];
      Times(p, b->in, o);
      for (int k = 0; k < 3; k++) b->lo[k] = std::min(b->lo[k], o[k]), b->hi[k] = std::max(b->hi[k], o[k]);
    }
    b->size = Size(*b);
  }
  // Whether its box reaches into the view: not when all of it is beyond one of its sides.
  static bool InView(const Eye& eye, const Moving& v) {
    double mid[3], half[3][3];
    Times(v.now + 9, eye.to, mid);
    for (int r = 0; r < 3; r++) {
      Times(v.now + r * 3, eye.to, half[r]);
      for (int k = 0; k < 3; k++)
        mid[k] += half[r][k] * (v.hi[r] + v.lo[r]) * 0.5, half[r][k] *= (v.hi[r] - v.lo[r]) * 0.5;
    }
    auto beyond = [&](double x, double y, double w, double least) {
      double most = mid[0] * x + mid[1] * y + mid[2] * w;
      for (const double* h : half) most += std::fabs(h[0] * x + h[1] * y + h[2] * w);
      return most < least;
    };
    return !beyond(0, 0, 1, kNear) && !beyond(1, 0, 1, 0) && !beyond(-1, 0, 1, 0) && !beyond(0, 1, 1, 0) &&
           !beyond(0, -1, 1, 0);
  }
  // The tiles its box may show in, row by row; whether there are any. What is nearer than kNear is cut off: a car right
  // behind the camera, whose box begins beside it, would take the whole picture else.
  static bool See(const Eye& eye, Moving* v) {
    double at[8][3], seen[8][2], cut[12][2], from[kDown], to[kDown];
    int cuts = 0, top = kDown, bottom = 0;
    for (int y = 0; y < kDown; y++) from[y] = 1e30, to[y] = -1e30;
    // Places in tiles from the picture's upper left corner. A pixel's nearest depth may be its neighbour's: a pixel
    // more all round.
    auto place = [](const double* p, double* o) {
      o[0] = (p[0] / p[2] * 0.5 + 0.5) * kAcross, o[1] = (0.5 - p[1] / p[2] * 0.5) * kDown;
    };
    auto line = [&](const double* p, const double* o) {
      constexpr double kMore = 0.14;
      if (p[1] > o[1]) std::swap(p, o);
      const double rise = o[1] - p[1];
      const int first = int(std::clamp(p[1] - kMore, 0.0, double(kDown)));
      const int last = int(std::floor(std::clamp(o[1] + kMore, -1.0, kDown - 1.0)));
      top = std::min(top, first), bottom = std::max(bottom, last + 1);
      for (int y = first; y <= last; y++) {
        const double s = rise > 1e-9 ? std::clamp((y - kMore - p[1]) / rise, 0.0, 1.0) : 0.0;
        const double t = rise > 1e-9 ? std::clamp((y + 1 + kMore - p[1]) / rise, 0.0, 1.0) : 1.0;
        const double x0 = p[0] + (o[0] - p[0]) * s, x1 = p[0] + (o[0] - p[0]) * t;
        from[y] = std::min(from[y], std::min(x0, x1) - kMore), to[y] = std::max(to[y], std::max(x0, x1) + kMore);
      }
    };
    for (int c = 0; c < 8; c++) {
      double p[3];
      const double o[3] = {c & 1 ? v->hi[0] : v->lo[0], c & 2 ? v->hi[1] : v->lo[1], c & 4 ? v->hi[2] : v->lo[2]};
      Times(o, v->now, p);
      for (int k = 0; k < 3; k++) p[k] += v->now[9 + k];
      Times(p, eye.to, at[c]);
      if (at[c][2] >= kNear) place(at[c], seen[c]);
    }
    for (int c = 0; c < 8; c++)
      for (int e = 1; e < 8; e *= 2) {
        if (c & e) continue;
        const double *p = at[c], *o = at[c | e];
        const bool behind = p[2] < kNear;
        if (behind && o[2] < kNear) continue;
        if (behind || o[2] < kNear) {
          const double t = (kNear - p[2]) / (o[2] - p[2]);
          const double q[3] = {p[0] + (o[0] - p[0]) * t, p[1] + (o[1] - p[1]) * t, kNear};
          place(q, cut[cuts]);
          for (int i = 0; i < cuts; i++) line(cut[cuts], cut[i]);
          line(cut[cuts++], seen[behind ? c | e : c]);
        } else {
          line(seen[c], seen[c | e]);
        }
      }
    bool any = false;
    v->top = uint8_t(top), v->bottom = uint8_t(bottom);
    for (int y = top; y < bottom; y++) {
      v->from[y] = uint8_t(std::clamp(from[y], 0.0, double(kAcross)));
      v->to[y] = uint8_t(std::ceil(std::clamp(to[y], 0.0, double(kAcross))));
      any = any || v->from[y] < v->to[y];
    }
    return any;
  }

  // ---- bones
  struct Part {
    Extent box;     // of the vertices that follow it most, in the mesh's own space
    uint32_t bone;  // its three registers: from the palette's 3 * bone on
  };
  struct Skin {
    uint32_t first = 0, count = 0;  // in parts_, the bone with the most vertices first
  };
  void NoteBones(uint64_t key, const float (*m)[4], const Points& p) {
    auto it = skin_.find(key);
    if (it == skin_.end()) {
      if (p.count > left_ && left_ < kLook) return;  // (enough for this frame; the others in the next ones)
      left_ -= std::min(left_, p.count);
      it = skin_.emplace(key, Look(p)).first;
    }
    const Skin s = it->second;
    for (uint32_t i = 0; i < (m[3][3] < kLimbs ? s.count : std::min(s.count, 1u)); i++) {
      const uint32_t bone = parts_[s.first + i].bone;
      if (bone >= p.bones || now_.things.size() >= kThings) return;
      const float(*b)[4] = p.palette + bone * 3;
      if (!Turns(b)) return;
      Thing t = {};
      for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) t.m[r][c] = b[0][r] * m[0][c] + b[1][r] * m[1][c] + b[2][r] * m[2][c];
      for (int c = 0; c < 4; c++) t.m[3][c] += m[3][c], t.home[c] = m[3][c];
      t.first = uint32_t(now_.keys.size()), t.keys = 1, t.part = s.first + i + 1, t.nth = i;
      now_.things.push_back(t);
      now_.keys.push_back(key + i * 0x9E3779B97F4A7C15ull);
    }
  }
  // Whether the three columns turn and move, nothing else: a bone, as a palette should have them.
  static bool Turns(const float (*b)[4]) {
    for (int i = 0; i < 3; i++)
      for (int k = i; k < 3; k++) {
        const float d = b[i][0] * b[k][0] + b[i][1] * b[k][1] + b[i][2] * b[k][2];
        if (!(std::fabs(d - (i == k ? 1.0f : 0.0f)) < 0.05f)) return false;
      }
    return true;
  }
  Skin Look(const Points& p) {
    Extent box[256];
    uint32_t many[256] = {}, order[256], used = 0;
    for (uint32_t i = 0; p.at && p.bone && i < p.count; i++) {
      const uint8_t* b = p.bone + size_t(i) * p.bone_stride;
      const uint8_t* w = p.weight ? p.weight + size_t(i) * p.weight_stride : nullptr;
      int lane = 0;
      for (int k = 1; w && k < 4; k++)
        if (w[Lane(k, p.weight_bgra)] > w[Lane(lane, p.weight_bgra)]) lane = k;
      const uint8_t n = b[Lane(lane, p.bone_bgra)];
      if (!many[n]++) box[n].Clear(), order[used++] = n;
      float v[3];
      std::memcpy(v, p.at + size_t(i) * p.stride, sizeof v);
      box[n].Take(v);
    }
    std::sort(order, order + used,
              [&](uint32_t x, uint32_t y) { return many[x] != many[y] ? many[x] > many[y] : x < y; });
    Skin s;
    s.first = uint32_t(parts_.size()), s.count = std::min(used, kBones);
    for (uint32_t i = 0; i < s.count; i++) parts_.push_back({box[order[i]], order[i]});
    return s;
  }
  static int Lane(int k, bool bgra) { return bgra && k < 3 ? 2 - k : k; }

  // ---- the same thing a frame ago
  struct Frame {
    std::vector<Thing> things;
    std::vector<uint64_t> keys;
  };
  void Index() {
    if (indexed_) return;
    slot_.assign(kSlots, 0);
    for (size_t i = 0; i < last_.things.size(); i++)
      for (uint32_t k = 0; !last_.things[i].nth && k < std::min(last_.things[i].keys, kKeys); k++) {
        size_t s = Slot(last_.keys[last_.things[i].first + k]);
        while (slot_[s]) s = (s + 1) % kSlots;
        slot_[s] = uint32_t(i * kKeys + k + 1);
      }
    indexed_ = true;
  }
  static size_t Slot(uint64_t key) { return size_t((key * 0x9E3779B97F4A7C15ull) >> 49); }  // of kSlots
  // Drawn with one of its draws, and nearest to where the thing would have been had it stood still (several cars of one
  // kind are drawn from the same buffers).
  const Thing* Before(const Thing& t, const double* at, const double* still, const Eye& then) const {
    double least = kStep * kStep;
    const Thing* best = nullptr;
    for (uint32_t k = 0; k < std::min(t.keys, kKeys); k++) {
      const uint64_t key = now_.keys[t.first + k];
      for (size_t s = Slot(key); slot_[s]; s = (s + 1) % kSlots) {
        const Thing& l = last_.things[(slot_[s] - 1) / kKeys];
        if (last_.keys[l.first + (slot_[s] - 1) % kKeys] != key || &l == best) continue;
        double p[3];
        then.Middle(l.home, p);
        for (int i = 0; i < 3; i++) p[i] -= at[i] + still[i];
        if (Dot(p) < least) least = Dot(p), best = &l;
      }
    }
    return best;
  }

  // ---- parts and wholes
  // Whether the middle of `a` moved as a point of `b` does.
  bool GoesWith(const Moving& a, const Moving& b) const {
    double v[3], p[3];
    for (int k = 0; k < 3; k++) v[k] = a.mid[k] - b.mid[k];
    if (Dot(v) > kReach * kReach) return false;
    Times(a.mid, b.go, p);
    for (int k = 0; k < 3; k++) p[k] += b.go[9 + k] - a.was[k];
    const double most = 5e-5 * std::sqrt(Dot(a.mid)) + round_ + 5e-5;
    return Dot(p) < most * most;
  }
  // A part of a larger thing found before counts as that; what was found before and is a part of this one, as this
  // one. (A thing's draws come one after another: the last found first.)
  void Add(Moving v) {
    const bool large = v.size > kLarge;
    for (std::vector<Moving>* list : {&small_, &large_}) {
      const size_t n = list->size(), from = list == &small_ ? (large ? n : n - std::min(n, kLast)) : 0;
      for (size_t i = n; i-- > from;)
        if (Moving& b = (*list)[i]; b.size >= v.size && GoesWith(v, b)) return Around(&b, v);
    }
    for (std::vector<Moving>* list : {&small_, &large_}) {
      if (list == &large_ && !large) break;
      for (size_t i = list->size(), end = large ? 0 : i - std::min(i, kLast); i-- > end;)
        if (Moving& b = (*list)[i]; b.size < v.size && GoesWith(b, v)) {
          Around(&v, b);
          b = list->back();
          list->pop_back();
        }
    }
    (v.size > kLarge ? large_ : small_).push_back(v);
  }

  static constexpr uint32_t kKeys = 3;       // of a thing's draws, those it is found again by
  static constexpr size_t kSlots = 1 << 15;  // more than twice kThings * kKeys
  Frame now_, last_;
  std::vector<Moving> small_, large_;  // what moves
  std::vector<Thing> homes_;           // the cars and people that move, a part of each
  std::vector<Seen> seen_;
  std::vector<int> order_;
  std::vector<uint32_t> slot_;
  bool indexed_ = false;
  std::unordered_map<uint64_t, Extent> box_;  // by draw
  std::vector<uint64_t> wanted_;              // draws to be measured when they come next
  std::unordered_map<uint64_t, Skin> skin_;   // skinned draws
  std::vector<Part> parts_;
  uint32_t left_ = kLook;
  double round_ = 0;  // how far off a matrix may be, metres
};

}  // namespace recomp::gfx
