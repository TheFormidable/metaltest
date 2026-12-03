// MetalTest - CPU reference image of the scene (included from scene.mm)
//
// A line-by-line C++ port of shaders/scene.metal and of the passes sceneFrame() encodes: animate, the fractal into two
// RGBA16Float targets, the instanced cubes with a Depth32Float Less test, the half-resolution bloom and the composite
// into BGRA8Unorm. Arithmetic is in double (the ideal the GPU approximates); every value the GPU stores in a half or
// 8-bit target is rounded the same way here (half: round to nearest even; unorm8: round to nearest). Rasterisation
// follows Metal's rules: pixel centres at +0.5, top-left fill rule, perspective-correct varyings, no culling.
// The comparison against the GPU snapshot is therefore an oracle of the driver's result, not of another driver's.

namespace sref {

struct d3 {
  double x, y, z;
};
static inline d3 operator+(d3 a, d3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline d3 operator-(d3 a, d3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline d3 operator*(d3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static inline d3 operator*(double s, d3 a) { return a * s; }
static inline d3 operator*(d3 a, d3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
static inline double dot(d3 a, d3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline double len(d3 a) { return sqrt(dot(a, a)); }
static inline d3 norm(d3 a) { return a * (1.0 / len(a)); }
static inline d3 cross(d3 a, d3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline double clampd(double v, double lo, double hi) { return std::min(std::max(v, lo), hi); }
static inline d3 cosv(d3 a) { return {cos(a.x), cos(a.y), cos(a.z)}; }
static inline d3 mixv(d3 a, d3 b, double t) { return a + (b - a) * t; }
static inline double fractd(double v) { return v - floor(v); }

// IEEE binary16, round to nearest even (what a GPU does when it writes a half or converts float -> half)
static uint16_t toHalf(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u, mant = x & 0x7fffffu;
  int exp = int((x >> 23) & 0xff);
  if (exp == 255) return uint16_t(sign | 0x7c00u | (mant ? 0x200u : 0));
  int e = exp - 127 + 15;
  if (e >= 31) return uint16_t(sign | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return uint16_t(sign);
    mant |= 0x800000u;
    int shift = 14 - e;
    uint32_t h = mant >> shift, rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) h++;
    return uint16_t(sign | h);
  }
  uint32_t h = uint32_t(e << 10) | (mant >> 13), rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;
  return uint16_t(sign | h);
}
static float fromHalf(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, mant = h & 0x3ffu, x;
  if (exp == 0) {
    if (!mant) x = sign;
    else {
      int e = -1;
      do {
        e++;
        mant <<= 1;
      } while (!(mant & 0x400u));
      x = sign | uint32_t(127 - 15 - e) << 23 | (mant & 0x3ffu) << 13;
    }
  } else if (exp == 31) x = sign | 0x7f800000u | mant << 13;
  else x = sign | (exp + 127 - 15) << 23 | mant << 13;
  float f;
  memcpy(&f, &x, 4);
  return f;
}
static inline double hq(double v) { return fromHalf(toHalf(float(v))); }  // store to a half and read back
struct H4 {
  double v[4];
};

struct Cam {
  d3 ro, fw, rt, up;
};
static Cam camera(double time) {
  double a = time * 0.28;
  Cam c;
  c.ro = {3.7 * sin(a), 0.65 + 0.2 * sin(a * 2), 3.7 * cos(a)};
  c.fw = norm(c.ro * -1.0);
  c.rt = norm(cross(c.fw, {0, 1, 0}));
  c.up = cross(c.rt, c.fw);
  return c;
}
static double bulb(d3 p, uint32_t n) {
  d3 z = p;
  double dr = 1, r = 0;
  for (uint32_t i = 0; i < n; i++) {
    r = len(z);
    if (r > 2.5) break;
    r = std::max(r, 0.0001);
    double th = acos(clampd(z.z / r, -1.0, 1.0)), ph = atan2(z.y, z.x);
    double r7 = pow(r, 7.0);
    dr = 8.0 * r7 * dr + 1.0;
    double zr = r7 * r;
    th *= 8;
    ph *= 8;
    z = zr * d3{sin(th) * cos(ph), sin(th) * sin(ph), cos(th)} + p;
  }
  return 0.5 * log(std::max(r, 0.0001)) * r / std::max(dr, 0.0001);
}
static inline double field(d3 p, uint32_t n) { return std::min(bulb(p, n), p.y + 1.35); }
static d3 normalAt(d3 p, uint32_t n) {
  double e = 0.0015;
  d3 g = {field(p + d3{e, 0, 0}, n) - field(p - d3{e, 0, 0}, n), field(p + d3{0, e, 0}, n) - field(p - d3{0, e, 0}, n),
          field(p + d3{0, 0, e}, n) - field(p - d3{0, 0, e}, n)};
  return norm(g + d3{1e-8, 1e-8, 1e-8});
}
// sceneFragment: returns the two half4 render targets, already rounded to half
static void fractal(double ux, double uy, double W, double Hh, uint32_t steps, uint32_t iters, double time, H4 &color, H4 &aux) {
  double qx = (ux * 2 - 1) * (W / Hh), qy = uy * 2 - 1;
  Cam c = camera(time);
  d3 rd = norm(c.fw + qx * c.rt * 0.78 + qy * c.up * 0.78);
  double t = 0, glow = 0;
  bool hit = false;
  d3 p = c.ro;
  for (uint32_t i = 0; i < steps; i++) {
    p = c.ro + rd * t;
    double d = field(p, iters);
    glow += exp(-fabs(d) * 18) * 0.012;
    if (d < 0.0015) {
      hit = true;
      break;
    }
    t += clampd(d * 0.78, 0.001, 0.45);
    if (t > 14) break;
  }
  d3 col = d3{0.018, 0.032, 0.08} + d3{0.04, 0.10, 0.19} * std::max(rd.y, 0.0);
  d3 n = {0, 0, 0};
  double ao = 1;
  if (hit) {
    n = normalAt(p, iters);
    d3 l = norm({-0.7, 1, 0.4});
    double diff = std::max(dot(n, l), 0.0), shadow = 1, st = 0.02;
    for (uint32_t k = 0; k < 24; k++) {
      double sd = field(p + n * 0.004 + l * st, iters);
      shadow = std::min(shadow, 12 * std::max(sd, 0.0) / st);
      st += clampd(sd, 0.015, 0.3);
      if (st > 4) break;
    }
    for (uint32_t k = 1; k <= 4; k++) {
      double h = 0.035 * k;
      ao -= std::max(h - field(p + n * h, iters), 0.0) * 1.2;
    }
    ao = clampd(ao, 0.15, 1.0);
    d3 base = d3{0.5, 0.5, 0.5} + 0.5 * cosv(d3{0.0, 2.0, 4.0} + d3{1, 1, 1} * (len(p) * 5.5 + p.y * 3.0));
    if (p.y < -1.34) {
      double chk = (fractd(p.x * 2) + fractd(p.z * 2)) >= 0.5 ? 1.0 : 0.0;  // step(0.5, x) = x >= 0.5
      base = d3{0.10, 0.13, 0.20} * (0.5 + 0.5 * chk);
    }
    double spec = pow(std::max(dot(n, norm(l - rd)), 0.0), 48.0);
    col = base * ((0.18 + 1.6 * diff * shadow) * ao) + d3{1, 1, 1} * (spec * 1.8) +
          d3{0.10, 0.42, 0.7} * pow(1 - std::max(dot(n, rd * -1.0), 0.0), 3.0);
    col = mixv(col, d3{0.035, 0.05, 0.1}, 1 - exp(-t * 0.045));
  }
  col = col + d3{0.13, 0.55, 1.0} * glow;
  color = {{hq(col.x), hq(col.y), hq(col.z), 1}};
  aux = {{hq(n.x * 0.5 + 0.5), hq(n.y * 0.5 + 0.5), hq(n.z * 0.5 + 0.5), hq(hit ? clampd(t / 14, 0.0, 1.0) : 1.0)}};
}

struct Obj {
  double cx, cy, cz, cw, tr, tg, tb;
};

// 8-bit unorm conversion of a float in [0,1] (round to nearest)
static inline uint8_t unorm8(double v) { return uint8_t(lrint(clampd(v, 0.0, 1.0) * 255.0)); }

}  // namespace sref

// The whole frame `frame` (time = frame/60) at w x h. Returns RGBA8 rows top to bottom, like sceneImage().
static std::vector<uint8_t> sceneReferenceImage(NSUInteger W, NSUInteger H, uint32_t steps, uint32_t iters, uint32_t objects, long frame,
                                                double *msOut) {
  using namespace sref;
  double t0 = nowMs();
  const double time = double(float(frame) / 60.f);  // the shader receives float(fi)/60.f
  std::vector<H4> hdr(W * H), aux(W * H);
  H4 *hdrP = hdr.data(), *auxP = aux.data();  // blocks capture pointers, never the vectors (a block copies C++ objects)
  // fractal_mrt: pixel (x, y) from the top; the fullscreen triangle's uv.y is 0 at the bottom of the target
  dispatch_apply(H, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t y) {
    for (NSUInteger x = 0; x < W; x++) {
      double ux = (double(x) + 0.5) / double(W), uy = 1.0 - (double(y) + 0.5) / double(H);
      fractal(ux, uy, double(W), double(H), steps, iters, time, hdrP[y * W + x], auxP[y * W + x]);
    }
  });
  // animate (float a as the shader computes it)
  std::vector<Obj> ob(objects);
  for (uint32_t i = 0; i < objects; i++) {
    double a = double(float(i) * 2.399963f + float(time) * 0.23f);
    double r = 1.45 + double(i % 19) * 0.075;
    ob[i] = {cos(a) * r, sin(a * 1.7) * 0.9, sin(a) * r, 0.025 + double(i % 7) * 0.009,
             0.5 + 0.5 * cos(a), 0.5 + 0.5 * cos(a + 2), 0.5 + 0.5 * cos(a + 4)};
  }
  // geometry_instanced: 36 vertices per instance, Depth32Float cleared to 1, Less, writes on pass
  static const double verts[8][3] = {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1}, {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}};
  static const int ix[36] = {0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5};
  std::vector<float> depth(W * H, 1.0f);
  Cam cam = camera(time);
  const double aspect = double(W) / double(H);
  struct VO {
    double sx, sy, z, invw;
    d3 n;
  };
  for (uint32_t inst = 0; inst < objects; inst++) {
    const Obj &o = ob[inst];
    VO vo[36];
    for (int v = 0; v < 36; v++) {
      d3 p = {verts[ix[v]][0], verts[ix[v]][1], verts[ix[v]][2]};
      d3 wp = d3{o.cx, o.cy, o.cz} + p * o.cw, d = wp - cam.ro;
      double z = dot(d, cam.fw);
      double cx = dot(d, cam.rt) / (0.78 * aspect), cy = dot(d, cam.up) / 0.78, cz = z - 0.1, cw = z;
      vo[v] = {(cx / cw * 0.5 + 0.5) * double(W), (1.0 - (cy / cw * 0.5 + 0.5)) * double(H), cz / cw, 1.0 / cw, norm(p)};
    }
    for (int tri = 0; tri < 12; tri++) {
      const VO &A = vo[tri * 3], &B = vo[tri * 3 + 1], &C = vo[tri * 3 + 2];
      if (A.invw <= 0 || B.invw <= 0 || C.invw <= 0) continue;  // behind the eye: never happens in this scene
      double area = (B.sx - A.sx) * (C.sy - A.sy) - (B.sy - A.sy) * (C.sx - A.sx);
      if (area == 0) continue;
      double sgn = area > 0 ? 1 : -1;
      long x0 = std::max<long>(0, (long)floor(std::min({A.sx, B.sx, C.sx}))), x1 = std::min<long>(long(W) - 1, (long)ceil(std::max({A.sx, B.sx, C.sx})));
      long y0 = std::max<long>(0, (long)floor(std::min({A.sy, B.sy, C.sy}))), y1 = std::min<long>(long(H) - 1, (long)ceil(std::max({A.sy, B.sy, C.sy})));
      // edge (P,Q) is "top-left" in a y-down space when it is a top edge or a left edge of the (sign-normalised) triangle
      auto topLeft = [&](const VO &P, const VO &Q) {
        double ex = (Q.sx - P.sx) * sgn, ey = (Q.sy - P.sy) * sgn;
        return (ey == 0 && ex > 0) || ey < 0;
      };
      bool tlA = topLeft(B, C), tlB = topLeft(C, A), tlC = topLeft(A, B);
      for (long y = y0; y <= y1; y++)
        for (long x = x0; x <= x1; x++) {
          double px = double(x) + 0.5, py = double(y) + 0.5;
          double wa = ((C.sx - B.sx) * (py - B.sy) - (C.sy - B.sy) * (px - B.sx)) * sgn;
          double wb = ((A.sx - C.sx) * (py - C.sy) - (A.sy - C.sy) * (px - C.sx)) * sgn;
          double wc = ((B.sx - A.sx) * (py - A.sy) - (B.sy - A.sy) * (px - A.sx)) * sgn;
          if (wa < 0 || wb < 0 || wc < 0) continue;
          if ((wa == 0 && !tlA) || (wb == 0 && !tlB) || (wc == 0 && !tlC)) continue;
          double s = wa + wb + wc;
          double la = wa / s, lb = wb / s, lc = wc / s;
          float z = float(la * A.z + lb * B.z + lc * C.z);
          size_t k = size_t(y) * W + size_t(x);
          if (!(z < depth[k])) continue;
          depth[k] = z;
          double pa = la * A.invw, pb = lb * B.invw, pc = lc * C.invw, ps = pa + pb + pc;
          d3 n = (A.n * pa + B.n * pb + C.n * pc) * (1.0 / ps);
          double sh = 0.25 + std::max(dot(norm(n), norm({-1, 2, 1})), 0.0) * 1.7;
          // geometryFrag returns half4(half3(tint * sh), 1): the float result is converted to half once
          hdr[k] = {{hq(o.tr * sh), hq(o.tg * sh), hq(o.tb * sh), 1}};
        }
    }
  }
  // bloom_compute: half arithmetic, every intermediate rounded to half
  NSUInteger BW = W / 2, BH = H / 2;
  std::vector<H4> bright(BW * BH);
  for (NSUInteger y = 0; y < BH; y++)
    for (NSUInteger x = 0; x < BW; x++) {
      double c[3] = {0, 0, 0};
      for (NSUInteger yy = 0; yy < 2; yy++)
        for (NSUInteger xx = 0; xx < 2; xx++) {
          NSUInteger sx = std::min(x * 2 + xx, W - 1), sy = std::min(y * 2 + yy, H - 1);
          for (int j = 0; j < 3; j++) c[j] = hq(c[j] + std::max(hq(hdr[sy * W + sx].v[j] - hq(0.65)), 0.0));
        }
      bright[y * BW + x] = {{hq(c[0] * 0.25), hq(c[1] * 0.25), hq(c[2] * 0.25), 1}};
    }
  // composite: linear filtering, clamp to edge
  auto sample = [](const std::vector<H4> &t, NSUInteger tw, NSUInteger th, double u, double v, int ch) {
    double fx = u * double(tw) - 0.5, fy = v * double(th) - 0.5;
    double x0 = floor(fx), y0 = floor(fy), ax = fx - x0, ay = fy - y0;
    auto at = [&](double xi, double yi) {
      long cx = std::min<long>(std::max<long>(0, (long)xi), long(tw) - 1), cy = std::min<long>(std::max<long>(0, (long)yi), long(th) - 1);
      return t[size_t(cy) * tw + size_t(cx)].v[ch];
    };
    return (at(x0, y0) * (1 - ax) + at(x0 + 1, y0) * ax) * (1 - ay) + (at(x0, y0 + 1) * (1 - ax) + at(x0 + 1, y0 + 1) * ax) * ay;
  };
  std::vector<uint8_t> img(W * H * 4);
  uint8_t *imgP = img.data();
  const std::vector<H4> *hdrV = &hdr, *auxV = &aux, *brightV = &bright;
  dispatch_apply(H, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t y) {
    for (NSUInteger x = 0; x < W; x++) {
      double u = (double(x) + 0.5) / double(W), v = (double(y) + 0.5) / double(H);  // uv = (v.uv.x, 1 - v.uv.y)
      double c[3], b[3] = {0, 0, 0};
      for (int j = 0; j < 3; j++) c[j] = sample(*hdrV, W, H, u, v, j);
      double dx = 1.0 / double(BW), dy = 1.0 / double(BH);
      for (int yy = -2; yy <= 2; yy++)
        for (int xx = -2; xx <= 2; xx++)
          for (int j = 0; j < 3; j++) b[j] += sample(*brightV, BW, BH, u + xx * dx * 1.5, v + yy * dy * 1.5, j);
      double fog = sample(*auxV, W, H, u, v, 3);
      const double fc[3] = {0.012, 0.019, 0.035};
      uint8_t *o = imgP + (size_t(y) * W + x) * 4;
      for (int j = 0; j < 3; j++) {
        double cc = c[j] + b[j] * 0.045 + fc[j] * fog;
        cc = cc / (1 + cc);
        cc = pow(std::max(cc, 0.0), 1.0 / 2.2);
        o[j] = unorm8(hq(cc));  // half4(half3(c), 1) into BGRA8Unorm
      }
      o[3] = 255;
    }
  });
  if (msOut) *msOut = nowMs() - t0;
  return img;
}
