// MetalTest - pruebas nuevas de conformidad, todas con oráculo de CPU
// (incluido desde main.mm)

// ---- ayudas numéricas --------------------------------------------------------------------------------------------
static float h2f(uint16_t h) {
  uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  float v;
  if (e == 0) v = std::ldexp(float(m), -24);
  else if (e == 31) v = m ? NAN : INFINITY;
  else v = std::ldexp(float(m | 1024), int(e) - 25);
  return s ? -v : v;
}
// float a half con redondeo al par más cercano
static uint16_t f2h(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  uint32_t ax = x & 0x7fffffffu;
  if (ax >= 0x7f800000u) return uint16_t(sign | 0x7c00u | (ax > 0x7f800000u ? 0x200u : 0));
  if (ax >= 0x477ff000u) return uint16_t(sign | 0x7c00u);  // >= 65520: infinito
  if (ax < 0x38800000u) {                                  // subnormal de half
    if (ax < 0x33000000u) return uint16_t(sign);           // < 2^-25: cero
    uint32_t e = ax >> 23, m = (ax & 0x7fffffu) | 0x800000u;
    uint32_t shift = 126 - e;  // 14 + (127 - e) - 1 ... ver abajo
    // valor = m * 2^(e-150); en unidades de 2^-24: m * 2^(e-126)
    shift = 126 - e;
    uint32_t q = m >> shift, rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1))) q++;
    return uint16_t(sign | q);
  }
  uint32_t e = ((ax >> 23) - 112) << 10, m = (ax >> 13) & 0x3ffu;
  uint32_t r = sign | e | m, rem = ax & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (m & 1))) r++;
  return uint16_t(r);
}
static float roundHalf(float f) { return h2f(f2h(f)); }
// distancia en ULP entre dos float (por orden de bits)
static double ulpDiff(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) return (std::isnan(a) && std::isnan(b)) ? 0 : 1e30;
  if (a == b) return 0;
  auto ord = [](float f) {
    int32_t i;
    memcpy(&i, &f, 4);
    return i < 0 ? (int64_t)INT32_MIN - i : (int64_t)i;
  };
  return (double)std::llabs(ord(a) - ord(b));
}
static float srgbToLinear(float c) { return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f); }
// flotantes pequeños de RG11B10 (5 bits de exponente, mb de mantisa, sin signo)
static float smallFloat(uint32_t bits, int mb) {
  uint32_t e = bits >> mb, m = bits & ((1u << mb) - 1);
  if (e == 0) return std::ldexp(float(m), -14 - mb);
  if (e == 31) return m ? NAN : INFINITY;
  return std::ldexp(1.0f + float(m) / float(1u << mb), int(e) - 15);
}
static id<MTLSamplerState> sampler(MTLSamplerMinMagFilter f, MTLSamplerAddressMode a, void (^extra)(MTLSamplerDescriptor *) = nil) {
  auto d = [MTLSamplerDescriptor new];
  d.minFilter = f;
  d.magFilter = f;
  d.sAddressMode = a;
  d.tAddressMode = a;
  d.rAddressMode = a;
  if (extra) extra(d);
  auto s = [dev newSamplerStateWithDescriptor:d];
  require(s != nil, @"sampler state failed");
  return s;
}

// ---- matemática --------------------------------------------------------------------------------------------------
struct MathFn {
  const char *name;
  double specUlp;   // tolerancia de la especificación de Metal (fast math apagado)
  double grossUlp;  // por encima de esto es un error de traducción, no de precisión
  double absTol;    // o error absoluto aceptado (salidas cercanas a 0)
};
static const MathFn kMath[] = {
    {"sin", 4, 4096, 2e-6},       {"cos", 4, 4096, 2e-6},    {"tan", 6, 4096, 1e-5},        {"exp", 4, 4096, 0},
    {"exp2", 4, 4096, 0},         {"log", 4, 4096, 1e-6},    {"log2", 4, 4096, 1e-6},       {"pow", 16, 4096, 0},
    {"sqrt", 3, 64, 0},           {"rsqrt", 3, 64, 0},       {"atan2", 6, 4096, 2e-6},      {"fma", 0, 1, 0},
    {"fmod", 0, 1, 0},            {"floor", 0, 0, 0},        {"round", 0, 0, 0},            {"trunc", 0, 0, 0},
    {"fract", 0, 1, 0},           {"asin", 4, 4096, 2e-6},   {"tanh", 5, 4096, 2e-6},       {"div", 3, 64, 0},
    {"fast_sin", 1e9, 1e9, 1e-3}, {"fast_exp", 1e9, 1e9, 0}, {"fast_pow", 1e9, 1e9, 0}};
static const int kMathK = sizeof kMath / sizeof *kMath;
static double mathRef(int k, float x) {
  double X = x, P = double(fabsf(x) * 0.5f + 0.01f);
  switch (k) {
  case 0: return sin(X);
  case 1: return cos(X);
  case 2: return tan(double(x * 0.15f));
  case 3: return exp(X);
  case 4: return exp2(X);
  case 5: return log(P);
  case 6: return log2(P);
  case 7: return pow(P, 2.5);
  case 8: return sqrt(P);
  case 9: return 1.0 / sqrt(P);
  case 10: return atan2(X, P);
  case 11: return X * 1.5 - 0.25;
  case 12: return fmod(X, 1.75);
  case 13: return floor(double(x * 1.3f));
  case 14: return round(double(x * 3.3f));
  case 15: return trunc(double(x * 2.2f));
  case 16: return std::min(double(x) - floor(double(x)), double(0x1.fffffep-1f));
  case 17: return asin(double(x * 0.099f));
  case 18: return tanh(double(x * 0.3f));
  case 19: return X / P;
  case 20: return sin(X);
  case 21: return exp(double(x * 0.5f));
  case 22: return pow(P, 1.5);
  }
  return 0;
}

static void registerMoreTests() {
  reg("tests", "math_precision", [] {
    auto p = cps(fn(lib(@"math"), @"mathOracle"));
    const uint32_t n = 4096;
    auto a = buf(n * 4), b = buf(n * kMathK * 4);
    auto in = (float *)a.contents;
    for (uint32_t i = 0; i < n; i++) in[i] = -10.0f + 20.0f * float(i) / float(n - 1);
    memset(b.contents, 0xff, n * kMathK * 4);
    auto c = cmd(@"math precision");
    auto e = [c computeCommandEncoder];
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:b offset:0 atIndex:1];
    dispatch1(e, p, n);
    [e endEncoding];
    done(c);
    auto out = (float *)b.contents;
    NSMutableArray *gross = [NSMutableArray array], *offSpec = [NSMutableArray array];
    for (int k = 0; k < kMathK; k++) {
      double maxUlp = 0, maxAbs = 0;
      float worstX = 0;
      for (uint32_t i = 0; i < n; i++) {
        float g = out[i * kMathK + k], r = float(mathRef(k, in[i]));
        double u = ulpDiff(g, r), ab = fabs(double(g) - double(r));
        if (!std::isfinite(g) && std::isfinite(r)) u = 1e30;
        if (u > maxUlp) {
          maxUlp = u;
          worstX = in[i];
        }
        maxAbs = std::max(maxAbs, std::isfinite(ab) ? ab : 1e30);
        bool ok = u <= kMath[k].grossUlp || ab <= kMath[k].absTol;
        if (!ok && gross.count < 8) [gross addObject:fmt(@"%s(x=%g) got %.9g expected %.9g (%.0f ulp)", kMath[k].name, in[i], g, r, u)];
      }
      metric(fmt(@"max_ulp_%s", kMath[k].name), maxUlp);
      metric(fmt(@"max_abs_%s", kMath[k].name), maxAbs);
      if (maxUlp > kMath[k].specUlp && kMath[k].specUlp < 1e8) [offSpec addObject:fmt(@"%s %.0f ulp (x=%g)", kMath[k].name, maxUlp, worstX)];
    }
    require(gross.count == 0, [@"translation-level error: " stringByAppendingString:[gross componentsJoinedByString:@"; "]]);
    metricObj(@"over_metal_spec", offSpec);
    return offSpec.count ? fmt(@"23 functions, no gross error; over Metal's ULP spec: %@", [offSpec componentsJoinedByString:@", "])
                         : @"23 functions within Metal's ULP spec";
  });
  reg("tests", "half_conversion_math", [] {
    auto p = cps(fn(lib(@"math"), @"halfOracle"));
    const uint32_t n = 4096;
    auto a = buf(n * 4), b = buf(n * 12);
    auto in = (float *)a.contents;
    for (uint32_t i = 0; i < n; i++) {
      float x = -300.0f + 600.0f * float(i) / float(n - 1) + 0.000731f * float(i % 13);
      if (i % 64 == 63) x = (i & 64) ? 70000.0f : -65519.0f;
      if (i % 64 == 62) x = 6.1e-5f * float(i % 7);  // subnormales de half
      in[i] = x;
    }
    memset(b.contents, 0xff, n * 12);
    auto c = cmd(@"half oracle");
    auto e = [c computeCommandEncoder];
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:b offset:0 atIndex:1];
    dispatch1(e, p, n);
    [e endEncoding];
    done(c);
    auto o = (float *)b.contents;
    for (uint32_t i = 0; i < n; i++) {
      float x = in[i], h = roundHalf(x), a4 = roundHalf(x * 0.25f), bb = roundHalf(1.5f);
      float r[3] = {h, roundHalf(a4 * bb), roundHalf(a4 + h)};
      for (int k = 0; k < 3; k++) {
        float g = o[i * 3 + k];
        bool same = (g == r[k]) || (std::isnan(g) && std::isnan(r[k]));
        require(same, fmt(@"index %u op %d (x=%.9g): got %.9g expected %.9g", i, k, x, g, r[k]));
      }
    }
    return @"4096 conversions (round to nearest even, subnormals, overflow to inf), half mul and add exact";
  });
  reg("tests", "int32_library", [] {
    auto p = cps(fn(lib(@"math"), @"int32Oracle"));
    const uint32_t n = 4096;
    auto a = buf(n * 4), b = buf(n * 64);
    auto in = (uint32_t *)a.contents;
    for (uint32_t i = 0; i < n; i++) in[i] = i * 2654435761u ^ (i << 7);
    in[1] = 0x80000000u;
    in[2] = 0xffffffffu;
    in[3] = 0;
    memset(b.contents, 0xcd, n * 64);
    auto c = cmd(@"int32 oracle");
    auto e = [c computeCommandEncoder];
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:b offset:0 atIndex:1];
    dispatch1(e, p, n);
    [e endEncoding];
    done(c);
    static const char *names[] = {"mulhi_u", "mulhi_s", "div_u", "mod_u", "div_s", "mod_s", "popcount", "clz",
                                  "ctz", "reverse_bits", "rotate", "extract_bits", "insert_bits", "absdiff", "addsat_u", "addsat_s"};
    auto o = (uint32_t *)b.contents;
    for (uint32_t i = 0; i < n; i++) {
      uint32_t x = in[i], y = in[(i * 7u + 3u) & 4095u] | 1u;
      int32_t sx = int32_t(x), sy = int32_t((y >> 8) | 2u) * ((y & 2u) ? -1 : 1);
      uint32_t r[16];
      r[0] = uint32_t((uint64_t(x) * y) >> 32);
      r[1] = uint32_t(uint64_t(int64_t(sx) * sy) >> 32);
      r[2] = x / y;
      r[3] = x % y;
      r[4] = uint32_t(sx / sy);
      r[5] = uint32_t(sx % sy);
      r[6] = uint32_t(__builtin_popcount(x));
      r[7] = x ? uint32_t(__builtin_clz(x)) : 32;
      r[8] = x ? uint32_t(__builtin_ctz(x)) : 32;
      uint32_t rb = 0;
      for (int k = 0; k < 32; k++) rb |= ((x >> k) & 1u) << (31 - k);
      r[9] = rb;
      uint32_t s = y & 31u;
      r[10] = s ? (x << s) | (x >> (32 - s)) : x;
      r[11] = (x >> (y & 15u)) & 0x1ffu;
      uint32_t off = (y >> 4) & 15u, mask = 0x7fu << off;
      r[12] = (x & ~mask) | ((y << off) & mask);
      r[13] = uint32_t(sx > sy ? int64_t(sx) - sy : int64_t(sy) - sx);
      r[14] = uint64_t(x) + y > 0xffffffffull ? 0xffffffffu : x + y;
      int64_t ss = int64_t(sx) + sy;
      r[15] = uint32_t(int32_t(std::max<int64_t>(INT32_MIN, std::min<int64_t>(INT32_MAX, ss))));
      for (int k = 0; k < 16; k++)
        require(o[i * 16 + k] == r[k], fmt(@"index %u %s(x=0x%08x, y=0x%08x): got 0x%08x expected 0x%08x", i, names[k], x, y, o[i * 16 + k], r[k]));
    }
    return @"16 integer functions x 4096, exact";
  });
  reg("tests", "int64_math", [] {
    auto p = cps(fn(lib(@"math"), @"int64Oracle"));
    const uint32_t n = 1024;
    auto a = buf(n * 8), b = buf(n * 48);
    auto in = (uint64_t *)a.contents;
    for (uint32_t i = 0; i < n; i++) in[i] = (uint64_t(i) * 0x9e3779b97f4a7c15ull) ^ (uint64_t(i) << 40);
    in[1] = 0x8000000000000000ull;
    in[2] = ~0ull;
    memset(b.contents, 0xcd, n * 48);
    auto c = cmd(@"int64 oracle");
    auto e = [c computeCommandEncoder];
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:b offset:0 atIndex:1];
    dispatch1(e, p, n);
    [e endEncoding];
    done(c);
    auto o = (uint64_t *)b.contents;
    static const char *names[] = {"mul", "div_u", "mod_u", "div_s", "shifts", "ashr"};
    for (uint32_t i = 0; i < n; i++) {
      uint64_t x = in[i], y = in[(i * 13u + 5u) & 1023u] | 1ull;
      int64_t sx = int64_t(x), sy = int64_t((y >> 20) | 2ull) * ((y & 2ull) ? -1 : 1);
      uint64_t r[6] = {x * y, x / y, x % y, uint64_t(sx / sy), (x << (y & 63)) ^ (x >> ((y >> 6) & 63)), uint64_t(sx >> (y & 63))};
      for (int k = 0; k < 6; k++)
        require(o[i * 6 + k] == r[k], fmt(@"index %u %s: got 0x%016llx expected 0x%016llx", i, names[k], (unsigned long long)o[i * 6 + k],
                                          (unsigned long long)r[k]));
    }
    return @"6 64-bit operations x 1024, exact";
  });
  reg("tests", "simd_permute_vote_quad", [] {
    auto p = cps(fn(lib(@"simd2"), @"simdOps"));
    NSUInteger w = p.threadExecutionWidth;
    require(w == 8 || w == 16 || w == 32 || w == 64, fmt(@"unexpected SIMD width %lu", (unsigned long)w));
    NSUInteger tg = std::min<NSUInteger>(w * 2, p.maxTotalThreadsPerThreadgroup / w * w), groups = 16, n = tg * groups;
    auto b = buf(n * 64);
    memset(b.contents, 0xcd, n * 64);
    auto c = cmd(@"simd ops");
    auto e = [c computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:b offset:0 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [e endEncoding];
    done(c);
    auto o = (uint32_t *)b.contents;
    static const char *names[] = {"prefix_exclusive_sum", "prefix_inclusive_sum", "shuffle_xor", "shuffle_down", "shuffle_up", "broadcast",
                                  "max", "min", "and", "or", "xor", "ballot_lo", "ballot_hi", "all_any", "quad_sum", "quad_shuffle"};
    std::vector<uint32_t> v(w);
    for (uint32_t l = 0; l < w; l++) v[l] = l * 3u + 1u;
    uint32_t mx = 0, mn = ~0u, an = ~0u, orv = 0, xr = 0;
    uint64_t ballot = 0;
    for (uint32_t l = 0; l < w; l++) {
      mx = std::max(mx, v[l]);
      mn = std::min(mn, v[l] ^ 0x55u);
      an &= v[l] | 0xF0000000u;
      orv |= 1u << (l & 31u);
      xr ^= v[l];
      if (l % 3 == 0) ballot |= 1ull << l;
    }
    for (NSUInteger i = 0; i < n; i++) {
      uint32_t l = uint32_t(i % w);
      uint32_t ex = 0;
      for (uint32_t k = 0; k < l; k++) ex += v[k];
      uint32_t q = l & ~3u;
      uint32_t r[16] = {ex, ex + v[l], v[l ^ 5u], l + 3 < w ? v[l + 3] : 0, l >= 2 ? v[l - 2] : 0, v[7], mx, mn, an, orv, xr,
                        uint32_t(ballot), uint32_t(ballot >> 32), 1u | 2u, v[q] + v[q + 1] + v[q + 2] + v[q + 3], v[q + 2]};
      for (int k = 0; k < 16; k++) {
        if ((k == 3 && l + 3 >= w) || (k == 4 && l < 2)) continue;  // carriles sin fuente válida: no definidos
        require(o[i * 16 + k] == r[k], fmt(@"thread %lu lane %u %s: got %u expected %u", (unsigned long)i, l, names[k], o[i * 16 + k], r[k]));
      }
    }
    metric(@"simd_width", w);
    return fmt(@"16 SIMD/quad operations, width %lu, %lu threads", (unsigned long)w, (unsigned long)n);
  });
  reg("tests", "dispatch_nonuniform_shapes", [] {
    auto p = cps(fn(lib(@"compute2"), @"dispatchShape"));
    struct Case {
      uint32_t gx, gy, gz, tx, ty, tz;
    } cases[] = {{1000, 37, 3, 7, 5, 3}, {33, 1, 1, 32, 1, 1}, {1, 513, 2, 1, 64, 2}, {129, 65, 1, 16, 16, 1}};
    int partialSeen = 0, fullSeen = 0;
    for (auto &cs : cases) {
      if (cs.tx * cs.ty * cs.tz > p.maxTotalThreadsPerThreadgroup) continue;
      NSUInteger n = NSUInteger(cs.gx) * cs.gy * cs.gz;
      auto b = buf(n * 64);
      memset(b.contents, 0xcd, n * 64);
      simd_uint3 grid = {cs.gx, cs.gy, cs.gz};
      auto c = cmd(@"dispatch shapes");
      auto e = [c computeCommandEncoder];
      [e setComputePipelineState:p];
      [e setBuffer:b offset:0 atIndex:0];
      [e setBytes:&grid length:sizeof grid atIndex:1];
      [e dispatchThreads:MTLSizeMake(cs.gx, cs.gy, cs.gz) threadsPerThreadgroup:MTLSizeMake(cs.tx, cs.ty, cs.tz)];
      [e endEncoding];
      done(c);
      auto o = (uint32_t *)b.contents;
      uint32_t ng[3] = {(cs.gx + cs.tx - 1) / cs.tx, (cs.gy + cs.ty - 1) / cs.ty, (cs.gz + cs.tz - 1) / cs.tz};
      for (uint32_t z = 0; z < cs.gz; z++)
        for (uint32_t y = 0; y < cs.gy; y++)
          for (uint32_t x = 0; x < cs.gx; x++) {
            uint32_t id = (z * cs.gy + y) * cs.gx + x, g[3] = {x, y, z}, t[3] = {cs.tx, cs.ty, cs.tz}, gr[3] = {cs.gx, cs.gy, cs.gz};
            const uint32_t *v = o + size_t(id) * 16;
            uint32_t full[3], part[3];
            for (int d = 0; d < 3; d++) {
              require(v[d] == g[d], fmt(@"grid %ux%ux%u tg %ux%ux%u: thread %u,%u,%u position[%d] got %u", cs.gx, cs.gy, cs.gz, cs.tx, cs.ty, cs.tz, x, y,
                                        z, d, v[d]));
              require(v[3 + d] == g[d] / t[d], fmt(@"thread %u,%u,%u threadgroup_position[%d] got %u expected %u", x, y, z, d, v[3 + d], g[d] / t[d]));
              require(v[6 + d] == g[d] % t[d], fmt(@"thread %u,%u,%u thread_position_in_threadgroup[%d] got %u expected %u", x, y, z, d, v[6 + d],
                                                   g[d] % t[d]));
              require(v[13 + d] == ng[d], fmt(@"threadgroups_per_grid[%d] got %u expected %u", d, v[13 + d], ng[d]));
              full[d] = t[d];
              part[d] = std::min(t[d], gr[d] - (g[d] / t[d]) * t[d]);
            }
            bool isFull = v[9] == full[0] && v[10] == full[1] && v[11] == full[2];
            bool isPart = v[9] == part[0] && v[10] == part[1] && v[11] == part[2];
            require(isFull || isPart, fmt(@"thread %u,%u,%u threads_per_threadgroup %u,%u,%u is neither %u,%u,%u nor the edge's %u,%u,%u", x, y, z, v[9],
                                          v[10], v[11], full[0], full[1], full[2], part[0], part[1], part[2]));
            if (!(part[0] == full[0] && part[1] == full[1] && part[2] == full[2])) (isPart ? partialSeen : fullSeen)++;
            uint32_t li = v[6] + v[7] * v[9] + v[8] * v[9] * v[10];
            require(v[12] == li, fmt(@"thread %u,%u,%u thread_index_in_threadgroup got %u expected %u", x, y, z, v[12], li));
          }
    }
    metric(@"edge_threads_reporting_partial_size", partialSeen);
    metric(@"edge_threads_reporting_full_size", fullSeen);
    // más de 65535 grupos en y
    auto q = cps(fn(lib(@"compute2"), @"bigGrid"));
    const uint32_t gy = 70000;
    auto b = buf(gy * 2 * 4);
    memset(b.contents, 0, gy * 8);
    auto c = cmd(@"big grid");
    auto e = [c computeCommandEncoder];
    [e setComputePipelineState:q];
    [e setBuffer:b offset:0 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(2, gy, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    done(c);
    checkU(b, gy * 2, [](uint32_t i) { return i + 1; });
    // dispatch indirecto con argumentos escritos por la GPU
    auto mk = cps(fn(lib(@"compute2"), @"makeDispatchArgs")), tgt = cps(fn(lib(@"compute2"), @"indirectTarget"));
    auto args = buf(16, MTLResourceStorageModePrivate), cnt = buf(8);
    memset(cnt.contents, 0, 8);
    c = cmd(@"indirect dispatch");
    e = [c computeCommandEncoder];
    [e setBuffer:args offset:0 atIndex:0];
    dispatch1(e, mk, 1);
    [e endEncoding];
    e = [c computeCommandEncoder];
    [e setComputePipelineState:tgt];
    [e setBuffer:cnt offset:0 atIndex:0];
    [e dispatchThreadgroupsWithIndirectBuffer:args indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
    [e endEncoding];
    done(c);
    auto cv = (uint32_t *)cnt.contents;
    require(cv[0] == 120 && cv[1] == 50302, fmt(@"indirect dispatch: %u threads (expected 120), groups code %u (expected 50302)", cv[0], cv[1]));
    return fmt(@"4 non-uniform grids (edge groups report %@ size), 70000 groups in y, indirect dispatch",
               partialSeen && !fullSeen ? @"their partial" : (fullSeen && !partialSeen ? @"the full" : @"mixed"));
  });
  reg("tests", "hazard_untracked_heap_barriers", [] {
    auto w = cps(fn(lib(@"compute2"), @"hazardWrite")), r = cps(fn(lib(@"compute2"), @"hazardRead"));
    const uint32_t n = 1 << 20;
    auto hd = [MTLHeapDescriptor new];
    hd.storageMode = MTLStorageModePrivate;
    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    auto sa = [dev heapBufferSizeAndAlignWithLength:n * 4 options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    hd.size = (sa.size + sa.align) * 2;
    auto heap = [dev newHeapWithDescriptor:hd];
    require(heap != nil, @"untracked heap failed");
    auto A = [heap newBufferWithLength:n * 4 options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    auto B = [heap newBufferWithLength:n * 4 options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    require(A && B, @"heap buffers failed");
    auto C = buf(n * 4);
    for (int variant = 0; variant < 2; variant++) {
      uint32_t k = 3 + variant;
      memset(C.contents, 0xcd, n * 4);
      auto fence = [dev newFence];
      auto c = cmd(variant ? @"hazard concurrent" : @"hazard serial");
      auto e = variant ? [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [c computeCommandEncoder];
      [e setBuffer:A offset:0 atIndex:0];
      [e setBytes:&k length:4 atIndex:1];
      dispatch1(e, w, n, 256);
      if (variant) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
      else {
        id<MTLResource> res[1] = {A};
        [e memoryBarrierWithResources:res count:1];
      }
      [e setBuffer:A offset:0 atIndex:0];
      [e setBuffer:B offset:0 atIndex:1];
      [e setBytes:&n length:4 atIndex:2];
      dispatch1(e, r, n, 256);
      [e updateFence:fence];
      [e endEncoding];
      auto bl = [c blitCommandEncoder];
      [bl waitForFence:fence];
      [bl copyFromBuffer:B sourceOffset:0 toBuffer:C destinationOffset:0 size:n * 4];
      [bl endEncoding];
      done(c);
      checkU(C, n, [=](uint32_t i) { return (((i * 7919u) % n) * k + 1u) + ((n - 1u - i) * k + 1u); });
    }
    return @"untracked heap: memoryBarrierWithResources (serial) and memoryBarrierWithScope (concurrent), fence to blit; 2 x 1M exact";
  });
  reg("tests", "shared_event_wait_before_signal", [] {
    auto event = [dev newSharedEvent];
    if (!event) skip(@"shared event unavailable");
    auto other = [dev newCommandQueue];
    auto a = buf(4096, MTLResourceStorageModePrivate), b = buf(4096);
    memset(b.contents, 0, 4096);
    // el consumidor se envía PRIMERO y espera el valor 1, que el productor de otra cola da después
    auto d = [other commandBuffer];
    d.label = @"consumer first";
    [d encodeWaitForEvent:event value:1];
    auto e = [d blitCommandEncoder];
    [e copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:4096];
    [e endEncoding];
    auto sd = commitWithSignal(d);
    usleep(20000);
    auto c = cmd(@"producer second");
    e = [c blitCommandEncoder];
    [e fillBuffer:a range:NSMakeRange(0, 4096) value:0x5a];
    [e endEncoding];
    [c encodeSignalEvent:event value:1];
    done(c);
    wait(d, sd);
    checkU(b, 1024, [](uint32_t) { return 0x5a5a5a5au; });
    // señal desde la CPU: una espera de GPU en el valor 2 sigue cuando la CPU lo pone
    auto d2 = [other commandBuffer];
    d2.label = @"wait for CPU signal";
    [d2 encodeWaitForEvent:event value:2];
    e = [d2 blitCommandEncoder];
    [e fillBuffer:b range:NSMakeRange(0, 4096) value:0x33];
    [e endEncoding];
    auto s2 = commitWithSignal(d2);
    usleep(20000);
    double t0 = nowMs();
    event.signaledValue = 2;
    wait(d2, s2);
    metric(@"cpu_signal_to_gpu_done_ms", nowMs() - t0);
    checkU(b, 1024, [](uint32_t) { return 0x33333333u; });
    // aviso a la CPU (listener) cuando la GPU señala 3: latencia
    auto listener = [[MTLSharedEventListener alloc] init];
    dispatch_semaphore_t ls = dispatch_semaphore_create(0);
    __block uint64_t heard = 0;
    [event notifyListener:listener
                  atValue:3
                    block:^(id<MTLSharedEvent>, uint64_t) {
                      heard = nowNs();
                      dispatch_semaphore_signal(ls);
                    }];
    auto c3 = cmd(@"signal 3");
    [c3 encodeSignalEvent:event value:3];
    done(c3);
    double gpuDone = c3.GPUEndTime;
    require(dispatch_semaphore_wait(ls, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC)) == 0, @"shared event listener not called within 2 s");
    if (gpuDone > 0) metric(@"listener_latency_after_gpu_end_ms", double(heard) / 1e6 - gpuDone * 1000.0);
    return @"consumer queued before producer on another queue; CPU-side signal; listener notified";
  });
  reg("tests", "concurrent_queues", [] {
    auto p = cps(fn(lib(@"core"), @"integerOracle"));
    const uint32_t n = 1 << 22;
    auto q2 = [dev newCommandQueue];
    auto in = buf(n * 4), o1 = buf(n * 4), o2 = buf(n * 4);
    auto iv = (uint32_t *)in.contents;
    for (uint32_t i = 0; i < n; i++) iv[i] = i * 2654435761u;
    auto enc = [&](id<MTLCommandQueue> q, id<MTLBuffer> o, NSString *label) {
      auto c = [q commandBuffer];
      c.label = label;
      auto e = [c computeCommandEncoder];
      [e setBuffer:in offset:0 atIndex:0];
      [e setBuffer:o offset:0 atIndex:1];
      for (int k = 0; k < 4; k++) dispatch1(e, p, n, 256);
      [e endEncoding];
      return c;
    };
    // en serie y luego a la vez
    double t0 = nowMs();
    done(enc(queue, o1, @"serial 1"));
    done(enc(q2, o2, @"serial 2"));
    double serial = nowMs() - t0;
    memset(o1.contents, 0, n * 4);
    memset(o2.contents, 0, n * 4);
    t0 = nowMs();
    auto c1 = enc(queue, o1, @"concurrent 1"), c2 = enc(q2, o2, @"concurrent 2");
    auto s1 = commitWithSignal(c1), s2 = commitWithSignal(c2);
    wait(c1, s1);
    wait(c2, s2);
    double conc = nowMs() - t0;
    for (uint32_t i = 0; i < n; i += 997) {
      uint32_t r = refInt(i * 2654435761u);
      require(((uint32_t *)o1.contents)[i] == r && ((uint32_t *)o2.contents)[i] == r, fmt(@"index %u wrong on one of the queues", i));
    }
    metric(@"serial_ms", serial);
    metric(@"concurrent_ms", conc);
    metric(@"overlap_factor", serial / std::max(conc, 1e-3));
    return fmt(@"two queues correct; serial %.2f ms, both at once %.2f ms", serial, conc);
  });
  reg("tests", "texture_buffer_offsets", [] {
    auto w = cps(fn(lib(@"compute2"), @"texBufferWrite")), r = cps(fn(lib(@"compute2"), @"texBufferRead"));
    const NSUInteger n = 1000;
    NSUInteger align = std::max<NSUInteger>(16, [dev minimumTextureBufferAlignmentForPixelFormat:MTLPixelFormatRGBA32Float]);
    NSUInteger bytes = ((n * 16 + align - 1) / align) * align;
    auto b = buf(align + bytes), out = buf(n * 16);
    memset(b.contents, 0, align + bytes);
    auto td = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                     width:n
                                                           resourceOptions:MTLResourceStorageModeShared
                                                                     usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite];
    auto t = [b newTextureWithDescriptor:td offset:align bytesPerRow:bytes];
    require(t != nil, fmt(@"texture buffer at offset %lu refused", (unsigned long)align));
    auto c = cmd(@"texture buffer");
    auto e = [c computeCommandEncoder];
    [e setTexture:t atIndex:0];
    dispatch1(e, w, n);
    [e endEncoding];
    e = [c computeCommandEncoder];
    [e setTexture:t atIndex:0];
    [e setBuffer:out offset:0 atIndex:0];
    dispatch1(e, r, n);
    [e endEncoding];
    done(c);
    auto raw = (float *)((uint8_t *)b.contents + align), o = (float *)out.contents;
    for (NSUInteger i = 0; i < n; i++) {
      float ex[4] = {float(i), float(i) * 2, float(i) * 3, 1};
      for (int k = 0; k < 4; k++) {
        require(raw[i * 4 + k] == ex[k], fmt(@"buffer behind the texture, texel %lu[%d]: got %g expected %g", (unsigned long)i, k, raw[i * 4 + k], ex[k]));
        require(o[i * 4 + k] == ex[k] + 0.5f, fmt(@"texture_buffer read, texel %lu[%d]: got %g expected %g", (unsigned long)i, k, o[i * 4 + k], ex[k] + 0.5f));
      }
    }
    require(((float *)b.contents)[0] == 0, @"texture buffer wrote before its offset");
    return fmt(@"RGBA32Float texture_buffer at offset %lu: writes land in the buffer, reads match", (unsigned long)align);
  });
  reg("tests", "buffer_offsets_packed", [] {
    auto p = cps(fn(lib(@"compute2"), @"packedReads"));
    const uint32_t n = 4096;
    auto a = buf(4 + n * 12), s = buf(4 + n * 4), o = buf(n * 4);
    auto fa = (float *)((uint8_t *)a.contents + 4);
    auto sa = (uint16_t *)((uint8_t *)s.contents + 4);
    for (uint32_t i = 0; i < n; i++) {
      fa[i * 3] = float(i % 97);
      fa[i * 3 + 1] = float(i % 13);
      fa[i * 3 + 2] = float(i % 7);
      sa[i * 2] = uint16_t(i);
      sa[i * 2 + 1] = uint16_t(i * 2 + 1);
    }
    memset(o.contents, 0xff, n * 4);
    auto c = cmd(@"packed offsets");
    auto e = [c computeCommandEncoder];
    [e setBuffer:a offset:4 atIndex:0];
    [e setBuffer:s offset:4 atIndex:1];
    [e setBuffer:o offset:0 atIndex:2];
    dispatch1(e, p, n);
    [e endEncoding];
    done(c);
    for (uint32_t i = 0; i < n; i++) {
      float ex = float(i % 97) + float(i % 13) * 2 + float(i % 7) * 4 + float(uint16_t(i)) + float(uint16_t(i * 2 + 1)) * 0.5f;
      float g = ((float *)o.contents)[i];
      require(g == ex, fmt(@"index %u: got %g expected %g", i, g, ex));
    }
    return @"packed_float3 and ushort2 buffers bound at offset 4: 4096 exact";
  });
  reg("tests", "managed_buffer_sync", [] {
    if (dev.hasUnifiedMemory) skip(@"unified memory: managed storage is not used");
    auto p = cps(fn(lib(@"compute2"), @"incr"));
    const uint32_t n = 1 << 16;
    auto b = buf(n * 4, MTLResourceStorageModeManaged);
    for (int round = 0; round < 3; round++) {
      auto v = (uint32_t *)b.contents;
      for (uint32_t i = 0; i < n; i++) v[i] = i + round * 1000;
      [b didModifyRange:NSMakeRange(0, n * 4)];
      auto c = cmd(@"managed");
      auto e = [c computeCommandEncoder];
      [e setBuffer:b offset:0 atIndex:0];
      dispatch1(e, p, n);
      [e endEncoding];
      auto bl = [c blitCommandEncoder];
      [bl synchronizeResource:b];
      [bl endEncoding];
      done(c);
      checkU(b, n, [=](uint32_t i) { return (i + round * 1000) * 2 + 1; });
    }
    return @"managed buffer: CPU write + didModifyRange, GPU update, synchronizeResource, 3 rounds exact";
  });
}

static void registerRasterTests() {
  reg("tests", "vertex_descriptor_instancing", [] {
    auto l = lib(@"raster2");
    auto vd = [MTLVertexDescriptor vertexDescriptor];
    vd.attributes[0].format = MTLVertexFormatFloat2;
    vd.attributes[0].offset = 0;
    vd.attributes[0].bufferIndex = 0;
    vd.attributes[1].format = MTLVertexFormatUChar4Normalized;
    vd.attributes[1].offset = 8;
    vd.attributes[1].bufferIndex = 0;
    vd.attributes[2].format = MTLVertexFormatHalf2;
    vd.attributes[2].offset = 12;
    vd.attributes[2].bufferIndex = 0;
    vd.attributes[3].format = MTLVertexFormatFloat;
    vd.attributes[3].offset = 0;
    vd.attributes[3].bufferIndex = 1;
    vd.attributes[4].format = MTLVertexFormatUChar4Normalized;
    vd.attributes[4].offset = 4;
    vd.attributes[4].bufferIndex = 1;
    vd.layouts[0].stride = 16;
    vd.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
    vd.layouts[1].stride = 8;
    vd.layouts[1].stepFunction = MTLVertexStepFunctionPerInstance;
    vd.layouts[1].stepRate = 1;
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = fn(l, @"stageInVert");
    d.fragmentFunction = fn(l, @"stageInFrag");
    d.vertexDescriptor = vd;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    auto p = rps(d);
    struct V {
      float x, y;
      uint8_t c[4];
      uint16_t k[2];
    };
    static_assert(sizeof(V) == 16, "vertex layout");
    uint16_t one = f2h(1.0f);
    auto vert = [&](float x, float y, uint8_t r) { return V{x, y, {r, 255, 255, 255}, {one, one}}; };
    // sin índices: 6 vértices; con índices: 2 de basura delante (baseVertex 2) y 4 esquinas
    V quad[6] = {vert(0, -1, 255), vert(1, -1, 255), vert(0, 1, 255), vert(1, -1, 255), vert(1, 1, 255), vert(0, 1, 255)};
    V idxv[6] = {vert(-9, -9, 0), vert(-9, -9, 0), vert(0, -1, 255), vert(1, -1, 255), vert(0, 1, 255), vert(1, 1, 255)};
    struct I {
      float off;
      uint8_t c[4];
    } inst[3] = {{5.0f, {255, 0, 0, 255}}, {-1.0f, {0, 255, 0, 255}}, {0.0f, {0, 0, 255, 255}}};
    uint32_t ix[6] = {0, 1, 2, 1, 3, 2};
    auto vb = buf(sizeof quad), vb2 = buf(sizeof idxv), ib = buf(sizeof inst), xb = buf(sizeof ix);
    memcpy(vb.contents, quad, sizeof quad);
    memcpy(vb2.contents, idxv, sizeof idxv);
    memcpy(ib.contents, inst, sizeof inst);
    memcpy(xb.contents, ix, sizeof ix);
    for (int indexed = 0; indexed < 2; indexed++) {
      auto t = tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget);
      auto c = cmd(indexed ? @"stage_in indexed" : @"stage_in");
      auto e = [c renderCommandEncoderWithDescriptor:pass(t)];
      [e setRenderPipelineState:p];
      [e setVertexBuffer:indexed ? vb2 : vb offset:0 atIndex:0];
      [e setVertexBuffer:ib offset:0 atIndex:1];
      if (indexed)
        [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                      indexCount:6
                       indexType:MTLIndexTypeUInt32
                     indexBuffer:xb
               indexBufferOffset:0
                   instanceCount:2
                      baseVertex:2
                    baseInstance:1];
      else
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:2 baseInstance:1];
      [e endEncoding];
      auto b = readback(c, t);
      done(c);
      for (NSUInteger y = 0; y < 32; y++)
        for (NSUInteger x = 0; x < 32; x++) {
          auto v = pixelAt(b, x, y);
          int er = 0, eg = x < 16 ? 255 : 0, eb = x < 16 ? 0 : 255;
          require(abs(v[0] - er) <= 1 && abs(v[1] - eg) <= 1 && abs(v[2] - eb) <= 1 && v[3] == 255,
                  fmt(@"%@pixel %lu,%lu got %d,%d,%d,%d expected %d,%d,%d,255", indexed ? @"indexed, " : @"", (unsigned long)x, (unsigned long)y, v[0],
                      v[1], v[2], v[3], er, eg, eb));
        }
    }
    return @"float2/uchar4n/half2 per vertex, float/uchar4n per instance, baseInstance 1, indexed with baseVertex 2";
  });
  reg("tests", "points_lines_strips", [] {
    auto l = lib(@"raster2");
    auto mk = [&](MTLPrimitiveTopologyClass cls) {
      auto d = [MTLRenderPipelineDescriptor new];
      d.vertexFunction = fn(l, @"primVert");
      d.fragmentFunction = fn(l, @"primFrag");
      d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
      d.inputPrimitiveTopology = cls;
      return rps(d);
    };
    auto pp = mk(MTLPrimitiveTopologyClassPoint), pl = mk(MTLPrimitiveTopologyClassLine), pt = mk(MTLPrimitiveTopologyClassTriangle);
    simd_float4 white = {1, 1, 1, 1};
    auto run = [&](id<MTLRenderPipelineState> p, MTLPrimitiveType type, std::vector<simd_float4> v) {
      auto t = tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget);
      auto c = cmd(@"primitives");
      auto e = [c renderCommandEncoderWithDescriptor:pass(t)];
      [e setRenderPipelineState:p];
      [e setVertexBytes:v.data() length:v.size() * 16 atIndex:0];
      [e setFragmentBytes:&white length:16 atIndex:0];
      [e drawPrimitives:type vertexStart:0 vertexCount:v.size()];
      [e endEncoding];
      auto b = readback(c, t);
      done(c);
      return b;
    };
    auto lit = [](id<MTLBuffer> b, NSUInteger x, NSUInteger y) { return pixelAt(b, x, y)[0] > 128; };
    // punto de tamaño 8 en el centro: el cuadrado [12,20) x [12,20)
    auto b = run(pp, MTLPrimitiveTypePoint, {simd_make_float4(0, 0, 0.5f, 1)});
    int count = 0;
    for (NSUInteger y = 0; y < 32; y++)
      for (NSUInteger x = 0; x < 32; x++) {
        bool in = x >= 12 && x < 20 && y >= 12 && y < 20;
        count += lit(b, x, y);
        require(lit(b, x, y) == in, fmt(@"point size 8: pixel %lu,%lu %@", (unsigned long)x, (unsigned long)y, in ? @"not lit" : @"lit outside"));
      }
    // línea horizontal por el centro de la fila 8
    float yl = 1.0f - 2.0f * 8.5f / 32.0f;
    b = run(pl, MTLPrimitiveTypeLine, {simd_make_float4(-1, yl, 0.5f, 1), simd_make_float4(1, yl, 0.5f, 1)});
    int row = 0;
    for (NSUInteger x = 0; x < 32; x++) {
      row += lit(b, x, 8);
      require(!lit(b, x, 6) && !lit(b, x, 10), fmt(@"line: pixel %lu lit off its row", (unsigned long)x));
    }
    require(row >= 30, fmt(@"line: %d of 32 pixels lit on row 8", row));
    // tira de líneas en L: fila 8 y columna 4
    float xl = -1.0f + 2.0f * 4.5f / 32.0f;
    b = run(pl, MTLPrimitiveTypeLineStrip, {simd_make_float4(1, yl, 0.5f, 1), simd_make_float4(xl, yl, 0.5f, 1), simd_make_float4(xl, -1, 0.5f, 1)});
    int col = 0;
    for (NSUInteger y = 10; y < 32; y++) col += lit(b, 4, y);
    require(col >= 20, fmt(@"line strip: %d of 22 pixels lit on column 4", col));
    // tira de triángulos de pantalla completa
    b = run(pt, MTLPrimitiveTypeTriangleStrip, {simd_make_float4(-1, -1, 0.5f, 1), simd_make_float4(1, -1, 0.5f, 1), simd_make_float4(-1, 1, 0.5f, 1), simd_make_float4(1, 1, 0.5f, 1)});
    checkPixel(b, 255, 255, 255, 255);
    return fmt(@"point size 8 (%d px), line (%d px), line strip, triangle strip", count, row);
  });
  reg("tests", "discard_depth_export", [] {
    auto l = lib(@"raster2");
    auto a = [MTLRenderPipelineDescriptor new];
    a.vertexFunction = fn(l, @"fullTri");
    a.fragmentFunction = fn(l, @"discardDepthFrag");
    a.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    a.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    auto pa = rps(a);
    auto bdesc = [MTLRenderPipelineDescriptor new];
    bdesc.vertexFunction = fn(l, @"fullTri");
    bdesc.fragmentFunction = fn(l, @"solidFrag");
    bdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    bdesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    auto pb = rps(bdesc);
    auto dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionAlways;
    dd.depthWriteEnabled = YES;
    auto always = [dev newDepthStencilStateWithDescriptor:dd];
    dd.depthCompareFunction = MTLCompareFunctionLess;
    auto less = [dev newDepthStencilStateWithDescriptor:dd];
    auto t = tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget);
    auto z = tex(MTLPixelFormatDepth32Float, 32, 32, MTLTextureUsageRenderTarget);
    auto pd = pass(t);
    pd.depthAttachment.texture = z;
    pd.depthAttachment.loadAction = MTLLoadActionClear;
    pd.depthAttachment.clearDepth = 1;
    pd.depthAttachment.storeAction = MTLStoreActionDontCare;
    auto c = cmd(@"discard depth");
    auto e = [c renderCommandEncoderWithDescriptor:pd];
    float z0 = 0.9f, z1 = 0.5f;
    simd_float4 green = {0, 1, 0, 1};
    [e setRenderPipelineState:pa];
    [e setDepthStencilState:always];
    [e setVertexBytes:&z0 length:4 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e setRenderPipelineState:pb];
    [e setDepthStencilState:less];
    [e setVertexBytes:&z1 length:4 atIndex:0];
    [e setFragmentBytes:&green length:16 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    auto b = readback(c, t);
    done(c);
    for (NSUInteger y = 0; y < 32; y++)
      for (NSUInteger x = 0; x < 32; x++) {
        auto v = pixelAt(b, x, y);
        bool left = x < 16;
        require(left ? (v[1] == 255 && v[0] == 0) : (v[0] == 255 && v[1] == 0),
                fmt(@"pixel %lu,%lu got %d,%d,%d expected %@", (unsigned long)x, (unsigned long)y, v[0], v[1], v[2],
                    left ? @"green (discarded, depth kept at 1)" : @"red (fragment depth 0.25 rejects z 0.5)"));
      }
    return @"discard_fragment keeps depth; [[depth(any)]] output wins the depth test";
  });
  reg("tests", "mrt8_formats", [] {
    auto l = lib(@"raster2");
    MTLPixelFormat f[8] = {MTLPixelFormatRGBA8Unorm,    MTLPixelFormatRGBA16Float, MTLPixelFormatR32Float,     MTLPixelFormatRGB10A2Unorm,
                           MTLPixelFormatR8Uint,        MTLPixelFormatRGBA32Uint,  MTLPixelFormatRG11B10Float, MTLPixelFormatRG16Snorm};
    NSUInteger bpp[8] = {4, 8, 4, 4, 1, 16, 4, 4};
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = fn(l, @"fullTri");
    d.fragmentFunction = fn(l, @"mrt8Frag");
    for (int i = 0; i < 8; i++) d.colorAttachments[i].pixelFormat = f[i];
    auto p = rps(d);
    auto pd = [MTLRenderPassDescriptor renderPassDescriptor];
    NSMutableArray *ts = [NSMutableArray array];
    for (int i = 0; i < 8; i++) {
      auto t = tex(f[i], 4, 4, MTLTextureUsageRenderTarget);
      [ts addObject:t];
      pd.colorAttachments[i].texture = t;
      pd.colorAttachments[i].loadAction = MTLLoadActionClear;
      pd.colorAttachments[i].storeAction = MTLStoreActionStore;
      pd.colorAttachments[i].clearColor = MTLClearColorMake(0, 0, 0, 0);
    }
    auto c = cmd(@"mrt8");
    auto e = [c renderCommandEncoderWithDescriptor:pd];
    float z = 0.5f;
    [e setRenderPipelineState:p];
    [e setVertexBytes:&z length:4 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    NSMutableArray *rb = [NSMutableArray array];
    for (int i = 0; i < 8; i++) [rb addObject:readback(c, ts[i], 0, 0, bpp[i])];
    done(c);
    auto px = [&](int i) { return (const uint8_t *)((id<MTLBuffer>)rb[i]).contents + rowBytes(4, bpp[i]) * 2 + 2 * bpp[i]; };
    auto near = [](double a, double b, double t) { return fabs(a - b) <= t; };
    const uint8_t *p0 = px(0);
    require(near(p0[0], 51, 1) && near(p0[1], 102, 1) && near(p0[2], 153, 1) && near(p0[3], 204, 1),
            fmt(@"RGBA8Unorm got %d,%d,%d,%d", p0[0], p0[1], p0[2], p0[3]));
    const uint16_t *p1 = (const uint16_t *)px(1);
    require(h2f(p1[0]) == 1.5f && h2f(p1[1]) == -2.25f && h2f(p1[2]) == 0.125f && h2f(p1[3]) == 65504.0f,
            fmt(@"RGBA16Float got %g,%g,%g,%g", h2f(p1[0]), h2f(p1[1]), h2f(p1[2]), h2f(p1[3])));
    float p2;
    memcpy(&p2, px(2), 4);
    require(p2 == 3.14159274f, fmt(@"R32Float got %.9g", p2));
    uint32_t p3;
    memcpy(&p3, px(3), 4);
    require(near(p3 & 1023, 307, 1) && near((p3 >> 10) & 1023, 614, 1) && near((p3 >> 20) & 1023, 921, 1) && (p3 >> 30) == 3,
            fmt(@"RGB10A2Unorm got %u,%u,%u,%u", p3 & 1023, (p3 >> 10) & 1023, (p3 >> 20) & 1023, p3 >> 30));
    require(px(4)[0] == 200, fmt(@"R8Uint got %d", px(4)[0]));
    const uint32_t *p5 = (const uint32_t *)px(5);
    require(p5[0] == 1 && p5[1] == 0xFFFFFFFFu && p5[2] == 123456789u && p5[3] == 42, fmt(@"RGBA32Uint got %u,%u,%u,%u", p5[0], p5[1], p5[2], p5[3]));
    uint32_t p6;
    memcpy(&p6, px(6), 4);
    float r6 = smallFloat(p6 & 0x7ff, 6), g6 = smallFloat((p6 >> 11) & 0x7ff, 6), b6 = smallFloat(p6 >> 22, 5);
    require(r6 == 2.5f && g6 == 0.0625f && b6 == 100.0f, fmt(@"RG11B10Float got %g,%g,%g", r6, g6, b6));
    const int16_t *p7 = (const int16_t *)px(7);
    require(near(p7[0], -9830, 1) && near(p7[1], 22937, 1), fmt(@"RG16Snorm got %d,%d", p7[0], p7[1]));
    return @"8 color attachments (unorm, half, float, 10:10:10:2, uint8, uint32x4, 11:11:10 float, snorm16) exact";
  });
  reg("tests", "dual_source_blend", [] {
    auto l = lib(@"raster2");
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = fn(l, @"fullTri");
    d.fragmentFunction = fn(l, @"dualFrag");
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.colorAttachments[0].blendingEnabled = YES;
    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSource1Color;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSource1Alpha;
    d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorZero;
    auto p = rps(d);
    auto t = tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget);
    auto pd = pass(t);
    pd.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.2, 0.2, 1);
    auto c = cmd(@"dual source");
    auto e = [c renderCommandEncoderWithDescriptor:pd];
    float z = 0.5f;
    [e setRenderPipelineState:p];
    [e setVertexBytes:&z length:4 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    auto b = readback(c, t);
    done(c);
    checkPixel(b, 115, 51, 115, 255, 2);
    return @"src * src1.rgb + dst * (1 - src1.a) per channel";
  });
  reg("tests", "programmable_sample_positions", [] {
    if (!dev.programmableSamplePositionsSupported) skip(@"programmable sample positions not advertised");
    if (![dev supportsTextureSampleCount:4]) skip(@"4x MSAA not advertised");
    auto l = lib(@"raster2");
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = fn(l, @"posVert");
    d.fragmentFunction = fn(l, @"solidFrag");
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.rasterSampleCount = 4;
    auto p = rps(d);
    float xe = 16.5f / 32.0f * 2.0f - 1.0f;  // borde vertical a mitad del píxel 16
    simd_float4 rect[6] = {{-1, -1, 0.5f, 1}, {xe, -1, 0.5f, 1}, {-1, 1, 0.5f, 1}, {xe, -1, 0.5f, 1}, {xe, 1, 0.5f, 1}, {-1, 1, 0.5f, 1}};
    simd_float4 white = {1, 1, 1, 1};
    int got[2];
    for (int k = 0; k < 2; k++) {
      float sx = k ? 0.75f : 0.25f;
      MTLSamplePosition sp[4] = {MTLSamplePositionMake(sx, 0.5f), MTLSamplePositionMake(sx, 0.5f), MTLSamplePositionMake(sx, 0.5f),
                                 MTLSamplePositionMake(sx, 0.5f)};
      auto ms = tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget, 4);
      auto rt = tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget);
      auto pd = pass(ms);
      pd.colorAttachments[0].resolveTexture = rt;
      pd.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
      [pd setSamplePositions:sp count:4];
      auto c = cmd(@"sample positions");
      auto e = [c renderCommandEncoderWithDescriptor:pd];
      [e setRenderPipelineState:p];
      [e setVertexBytes:rect length:sizeof rect atIndex:0];
      [e setFragmentBytes:&white length:16 atIndex:0];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
      [e endEncoding];
      auto b = readback(c, rt);
      done(c);
      got[k] = pixelAt(b, 16, 10)[0];
      require(pixelAt(b, 15, 10)[0] > 250 && pixelAt(b, 17, 10)[0] < 5, @"pixels 15/17 wrong: the edge is not where expected");
    }
    require(got[0] > 250 && got[1] < 5, fmt(@"pixel 16: %d with samples at x=0.25 (expected 255), %d at x=0.75 (expected 0)", got[0], got[1]));
    return @"4 samples moved left/right of an edge change the resolved pixel";
  });
  reg("tests", "vertex_amplification_layers", [] {
    if (![dev supportsVertexAmplificationCount:2]) skip(@"vertex amplification x2 not advertised");
    auto l = lib(@"raster2");
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = fn(l, @"ampVert");
    d.fragmentFunction = fn(l, @"ampFrag");
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    d.maxVertexAmplificationCount = 2;
    auto p = rps(d);
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:32 height:32 mipmapped:NO];
    td.textureType = MTLTextureType2DArray;
    td.arrayLength = 2;
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    auto t = [dev newTextureWithDescriptor:td];
    require(t != nil, @"array render target failed");
    auto pd = pass(t);
    pd.renderTargetArrayLength = 2;
    auto c = cmd(@"amplification");
    auto e = [c renderCommandEncoderWithDescriptor:pd];
    [e setRenderPipelineState:p];
    MTLVertexAmplificationViewMapping map[2] = {{0, 0}, {0, 1}};
    [e setVertexAmplificationCount:2 viewMappings:map];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    auto b0 = readback(c, t, 0), b1 = readback(c, t, 1);
    done(c);
    checkPixel(b0, 0, 255, 0, 255);
    checkPixel(b1, 0, 0, 255, 255);
    return @"one draw, two views: amplification_id selects the colour, view mapping the layer";
  });
  reg("tests", "raster_order_groups", [] {
    if (!dev.rasterOrderGroupsSupported) skip(@"raster order groups not advertised");
    auto l = lib(@"rog");
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = fn(l, @"rogVert");
    d.fragmentFunction = fn(l, @"rogFrag");
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
    auto p = rps(d);
    auto rt = tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget);
    auto st = tex(MTLPixelFormatR32Uint, 32, 32, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    auto out = buf(rowBytes(32, 4) * 32);
    auto c = cmd(@"rog");
    auto bl = [c blitCommandEncoder];
    auto zero = buf(32 * 32 * 4);
    memset(zero.contents, 0, 32 * 32 * 4);
    [bl copyFromBuffer:zero sourceOffset:0 sourceBytesPerRow:128 sourceBytesPerImage:4096 sourceSize:MTLSizeMake(32, 32, 1) toTexture:st destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [bl endEncoding];
    auto e = [c renderCommandEncoderWithDescriptor:pass(rt)];
    [e setRenderPipelineState:p];
    [e setFragmentTexture:st atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:8];
    [e endEncoding];
    bl = [c blitCommandEncoder];
    [bl copyFromTexture:st sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(32, 32, 1) toBuffer:out destinationOffset:0 destinationBytesPerRow:rowBytes(32, 4) destinationBytesPerImage:rowBytes(32, 4) * 32];
    [bl endEncoding];
    done(c);
    for (NSUInteger y = 0; y < 32; y++)
      for (NSUInteger x = 0; x < 32; x++) {
        uint32_t v = *(const uint32_t *)pixelAt(out, x, y);
        require(v == 8, fmt(@"pixel %lu,%lu: %u read-modify-writes landed, expected 8", (unsigned long)x, (unsigned long)y, v));
      }
    return @"8 overlapping draws, ordered read-modify-write per pixel";
  });
  reg("tests", "tessellation_quad", [] {
    auto l = lib(@"tess");
    auto fk = cps(fn(l, @"tessFactors"));
    auto vd = [MTLVertexDescriptor vertexDescriptor];
    vd.attributes[0].format = MTLVertexFormatFloat4;
    vd.attributes[0].offset = 0;
    vd.attributes[0].bufferIndex = 0;
    vd.layouts[0].stride = 16;
    vd.layouts[0].stepFunction = MTLVertexStepFunctionPerPatchControlPoint;
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = fn(l, @"tessVert");
    d.fragmentFunction = fn(l, @"tessFrag");
    d.vertexDescriptor = vd;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    d.tessellationPartitionMode = MTLTessellationPartitionModeInteger;
    d.tessellationFactorStepFunction = MTLTessellationFactorStepFunctionPerPatch;
    d.tessellationOutputWindingOrder = MTLWindingClockwise;
    d.tessellationFactorFormat = MTLTessellationFactorFormatHalf;
    d.maxTessellationFactor = 16;
    auto p = rps(d);
    simd_float4 cp[4] = {{-1, -1, 0.5f, 1}, {1, -1, 0.5f, 1}, {1, 1, 0.5f, 1}, {-1, 1, 0.5f, 1}};
    auto cb = buf(sizeof cp), fb = buf(64, MTLResourceStorageModePrivate);
    memcpy(cb.contents, cp, sizeof cp);
    auto t = tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget);
    auto c = cmd(@"tessellation");
    auto ce = [c computeCommandEncoder];
    [ce setBuffer:fb offset:0 atIndex:0];
    dispatch1(ce, fk, 1);
    [ce endEncoding];
    auto e = [c renderCommandEncoderWithDescriptor:pass(t)];
    [e setRenderPipelineState:p];
    [e setCullMode:MTLCullModeNone];
    [e setVertexBuffer:cb offset:0 atIndex:0];
    [e setTessellationFactorBuffer:fb offset:0 instanceStride:0];
    [e drawPatches:4 patchStart:0 patchCount:1 patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];
    [e endEncoding];
    auto b = readback(c, t);
    done(c);
    for (NSUInteger y = 0; y < 32; y += 3)
      for (NSUInteger x = 0; x < 32; x += 3) {
        auto v = pixelAt(b, x, y);
        double u = (x + 0.5) / 32.0, vv = 1.0 - (y + 0.5) / 32.0;
        require(fabs(v[0] - u * 255) <= 3 && fabs(v[1] - vv * 255) <= 3 && v[3] == 255,
                fmt(@"pixel %lu,%lu got %d,%d expected %.0f,%.0f (u,v)", (unsigned long)x, (unsigned long)y, v[0], v[1], u * 255, vv * 255));
      }
    return @"quad patch, factors written by compute, position_in_patch interpolated over the screen";
  });
}

static void registerTextureTests() {
  reg("tests", "texture_formats_sampling", [] {
    auto l = lib(@"textures2");
    auto ps = cps(fn(l, @"sampleTexel")), pi = cps(fn(l, @"readTexelInt")), pu = cps(fn(l, @"readTexelUint"));
    auto nearest = sampler(MTLSamplerMinMagFilterNearest, MTLSamplerAddressModeClampToEdge);
    simd_float2 uv = {1.5f / 4, 2.5f / 4};
    NSMutableArray *skipped = [NSMutableArray array];
    int checked = 0;
    // un texel (1,2) con un valor conocido; el resto 0
    auto run = [&](NSString *name, MTLPixelFormat f, NSUInteger bpp, const void *texel, int kind, simd_float4 expect, float tol, bool block = false,
                   NSUInteger blockBytes = 0) {
      auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:4 height:4 mipmapped:NO];
      d.usage = MTLTextureUsageShaderRead;
      d.storageMode = hostTexStorage();
      auto t = [dev newTextureWithDescriptor:d];
      if (!t) {
        [skipped addObject:name];
        return;
      }
      if (block)
        [t replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:texel bytesPerRow:blockBytes];
      else {
        std::vector<uint8_t> img(16 * bpp, 0);
        memcpy(img.data() + (2 * 4 + 1) * bpp, texel, bpp);
        [t replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:img.data() bytesPerRow:4 * bpp];
      }
      auto o = buf(16);
      memset(o.contents, 0xff, 16);
      auto c = cmd(name);
      auto e = [c computeCommandEncoder];
      [e setTexture:t atIndex:0];
      [e setBuffer:o offset:0 atIndex:0];
      if (kind == 0) {
        [e setSamplerState:nearest atIndex:0];
        [e setBytes:&uv length:8 atIndex:1];
      }
      dispatch1(e, kind == 0 ? ps : kind == 1 ? pi : pu, 1);
      [e endEncoding];
      done(c);
      float g[4];
      if (kind == 0) memcpy(g, o.contents, 16);
      else
        for (int k = 0; k < 4; k++) g[k] = kind == 1 ? float(((int32_t *)o.contents)[k]) : float(((uint32_t *)o.contents)[k]);
      for (int k = 0; k < 4; k++)
        require(fabsf(g[k] - expect[k]) <= tol, fmt(@"%@: got %g,%g,%g,%g expected %g,%g,%g,%g", name, g[0], g[1], g[2], g[3], expect[0], expect[1],
                                                     expect[2], expect[3]));
      checked++;
    };
    uint8_t r8 = 77;
    run(@"R8Unorm", MTLPixelFormatR8Unorm, 1, &r8, 0, simd_make_float4(77 / 255.f, 0, 0, 1), 1e-3f);
    int8_t rg8s[2] = {-100, 50};
    run(@"RG8Snorm", MTLPixelFormatRG8Snorm, 2, rg8s, 0, simd_make_float4(-100 / 127.f, 50 / 127.f, 0, 1), 1e-3f);
    uint16_t rgba16[4] = {1000, 30000, 65535, 0};
    run(@"RGBA16Unorm", MTLPixelFormatRGBA16Unorm, 8, rgba16, 0, simd_make_float4(1000 / 65535.f, 30000 / 65535.f, 1, 0), 1e-4f);
    uint16_t rgba16f[4] = {f2h(1.5f), f2h(-0.375f), f2h(1024.0f), f2h(0.0009765625f)};
    run(@"RGBA16Float", MTLPixelFormatRGBA16Float, 8, rgba16f, 0, simd_make_float4(1.5f, -0.375f, 1024.0f, 0.0009765625f), 0);
    float r32 = 123.456f;
    run(@"R32Float", MTLPixelFormatR32Float, 4, &r32, 0, simd_make_float4(123.456f, 0, 0, 1), 0);
    uint32_t a2 = 100u | (500u << 10) | (1023u << 20) | (2u << 30);
    run(@"RGB10A2Unorm", MTLPixelFormatRGB10A2Unorm, 4, &a2, 0, simd_make_float4(100 / 1023.f, 500 / 1023.f, 1, 2 / 3.f), 1e-3f);
    // 3.0 = 1.5 * 2^1: exp 16, mant 0.5 -> 6 bits 32; 0.5 = 2^-1: exp 14; 6.0 = 1.5*2^2: exp 17, 5 bits 16
    uint32_t rg11 = (16u << 6 | 32u) | ((14u << 6) << 11) | ((17u << 5 | 16u) << 22);
    run(@"RG11B10Float", MTLPixelFormatRG11B10Float, 4, &rg11, 0, simd_make_float4(3.0f, 0.5f, 6.0f, 1), 0);
    uint32_t e5 = 256u | (128u << 9) | (64u << 18) | (16u << 27);
    run(@"RGB9E5Float", MTLPixelFormatRGB9E5Float, 4, &e5, 0, simd_make_float4(1.0f, 0.5f, 0.25f, 1), 0);
    uint8_t srgb[4] = {188, 128, 55, 200};
    run(@"RGBA8Unorm_sRGB", MTLPixelFormatRGBA8Unorm_sRGB, 4, srgb, 0,
        simd_make_float4(srgbToLinear(188 / 255.f), srgbToLinear(128 / 255.f), srgbToLinear(55 / 255.f), 200 / 255.f), 4e-3f);
    uint8_t bgra[4] = {10, 20, 30, 40};
    run(@"BGRA8Unorm", MTLPixelFormatBGRA8Unorm, 4, bgra, 0, simd_make_float4(30 / 255.f, 20 / 255.f, 10 / 255.f, 40 / 255.f), 1e-3f);
    int16_t r16i = -12345;
    run(@"R16Sint", MTLPixelFormatR16Sint, 2, &r16i, 1, simd_make_float4(-12345, 0, 0, 1), 0);
    uint32_t rg32u[2] = {0xDEADBEEFu, 7};
    run(@"RG32Uint", MTLPixelFormatRG32Uint, 8, rg32u, 2, simd_make_float4(float(0xDEADBEEFu), 7, 0, 1), 0);
    if (dev.supportsBCTextureCompression) {
      // BC1: color0 rojo 565, color1 azul; índice 1 solo en el texel 9 (x=1, y=2)
      uint8_t bc1[8] = {0x00, 0xF8, 0x1F, 0x00, 0, 0, 0, 0};
      uint32_t idx = 1u << 18;
      memcpy(bc1 + 4, &idx, 4);
      run(@"BC1_RGBA", MTLPixelFormatBC1_RGBA, 0, bc1, 0, simd_make_float4(0, 0, 1, 1), 2e-3f, true, 8);
      // BC3: alfa 200/50 con índice 1 en el texel 9 (bit 27); color verde (índice 0)
      uint8_t bc3[16] = {200, 50, 0, 0, 0, 0, 0, 0, 0xE0, 0x07, 0x1F, 0x00, 0, 0, 0, 0};
      uint64_t aidx = 1ull << 27;
      memcpy(bc3 + 2, &aidx, 6);
      run(@"BC3_RGBA", MTLPixelFormatBC3_RGBA, 0, bc3, 0, simd_make_float4(0, 1, 0, 50 / 255.f), 2e-3f, true, 16);
      uint8_t bc4[8] = {220, 30, 0, 0, 0, 0, 0, 0};
      memcpy(bc4 + 2, &aidx, 6);
      run(@"BC4_RUnorm", MTLPixelFormatBC4_RUnorm, 0, bc4, 0, simd_make_float4(30 / 255.f, 0, 0, 1), 2e-3f, true, 8);
    } else
      [skipped addObject:@"BC (not advertised)"];
    metric(@"formats_checked", checked);
    return skipped.count ? fmt(@"%d formats exact; not creatable here: %@", checked, [skipped componentsJoinedByString:@", "])
                         : fmt(@"%d formats exact (unorm, snorm, half, float, packed, shared exponent, sRGB, BGRA, int, BC)", checked);
  });
  reg("tests", "sampler_address_lod_compare", [] {
    auto l = lib(@"textures2");
    auto pm = cps(fn(l, @"samplerModes")), pl = cps(fn(l, @"sampleLevel")), pc = cps(fn(l, @"sampleCompare"));
    // 4x4: texel (x,y) = (x*60, y*60, 7, 255)
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = hostTexStorage();
    auto t = [dev newTextureWithDescriptor:d];
    uint8_t img[64];
    for (int y = 0; y < 4; y++)
      for (int x = 0; x < 4; x++) {
        uint8_t *p = img + (y * 4 + x) * 4;
        p[0] = uint8_t(x * 60);
        p[1] = uint8_t(y * 60);
        p[2] = 7;
        p[3] = 255;
      }
    [t replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:img bytesPerRow:16];
    int ks[7] = {-2, -1, 0, 3, 4, 5, 6};
    simd_float2 uv[7];
    for (int i = 0; i < 7; i++) uv[i] = simd_make_float2((ks[i] + 0.5f) / 4.0f, 1.5f / 4.0f);
    struct Mode {
      NSString *name;
      MTLSamplerAddressMode m;
    } modes[] = {{@"clamp_to_edge", MTLSamplerAddressModeClampToEdge},
                 {@"repeat", MTLSamplerAddressModeRepeat},
                 {@"mirrored_repeat", MTLSamplerAddressModeMirrorRepeat},
                 {@"clamp_to_border", MTLSamplerAddressModeClampToBorderColor}};
    for (auto &m : modes) {
      auto s = sampler(MTLSamplerMinMagFilterNearest, m.m, ^(MTLSamplerDescriptor *sd) {
        sd.borderColor = MTLSamplerBorderColorOpaqueWhite;
      });
      auto o = buf(7 * 16);
      auto c = cmd(m.name);
      auto e = [c computeCommandEncoder];
      [e setTexture:t atIndex:0];
      [e setSamplerState:s atIndex:0];
      [e setBuffer:o offset:0 atIndex:0];
      [e setBytes:uv length:sizeof uv atIndex:1];
      dispatch1(e, pm, 7);
      [e endEncoding];
      done(c);
      for (int i = 0; i < 7; i++) {
        int k = ks[i], x;
        bool border = false;
        if (m.m == MTLSamplerAddressModeClampToEdge) x = std::min(3, std::max(0, k));
        else if (m.m == MTLSamplerAddressModeRepeat) x = ((k % 4) + 4) % 4;
        else if (m.m == MTLSamplerAddressModeMirrorRepeat) {
          int period = ((k % 8) + 8) % 8;
          x = period < 4 ? period : 7 - period;
        } else {
          border = k < 0 || k > 3;
          x = std::min(3, std::max(0, k));
        }
        simd_float4 ex = border ? simd_make_float4(1, 1, 1, 1) : simd_make_float4(x * 60 / 255.f, 60 / 255.f, 7 / 255.f, 1);
        simd_float4 g = ((simd_float4 *)o.contents)[i];
        require(simd_reduce_max(simd_abs(g - ex)) < 2e-3f, fmt(@"%@ at texel %d: got %.3f,%.3f,%.3f,%.3f expected %.3f,%.3f,%.3f,%.3f", m.name, k, g[0],
                                                               g[1], g[2], g[3], ex[0], ex[1], ex[2], ex[3]));
      }
    }
    // límites de LOD: 8x8 con 4 niveles, nivel n relleno con n*60
    auto md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:YES];
    md.usage = MTLTextureUsageShaderRead;
    md.storageMode = hostTexStorage();
    auto mt = [dev newTextureWithDescriptor:md];
    for (NSUInteger lv = 0; lv < 4; lv++) {
      NSUInteger s = 8 >> lv;
      std::vector<uint8_t> px(s * s * 4);
      for (size_t i = 0; i < s * s; i++) {
        px[i * 4] = uint8_t(lv * 60);
        px[i * 4 + 1] = 0;
        px[i * 4 + 2] = 0;
        px[i * 4 + 3] = 255;
      }
      [mt replaceRegion:MTLRegionMake2D(0, 0, s, s) mipmapLevel:lv withBytes:px.data() bytesPerRow:s * 4];
    }
    struct L {
      float lod, minC, maxC;
      int expect;
    } ls[] = {{3, 0, 1, 1}, {0, 2, 16, 2}, {2, 0, 16, 2}};
    for (auto &q : ls) {
      auto s = sampler(MTLSamplerMinMagFilterNearest, MTLSamplerAddressModeClampToEdge, ^(MTLSamplerDescriptor *sd) {
        sd.mipFilter = MTLSamplerMipFilterNearest;
        sd.lodMinClamp = q.minC;
        sd.lodMaxClamp = q.maxC;
      });
      auto o = buf(16);
      auto c = cmd(@"lod clamp");
      auto e = [c computeCommandEncoder];
      [e setTexture:mt atIndex:0];
      [e setSamplerState:s atIndex:0];
      [e setBuffer:o offset:0 atIndex:0];
      [e setBytes:&q.lod length:4 atIndex:1];
      dispatch1(e, pl, 1);
      [e endEncoding];
      done(c);
      float r = ((float *)o.contents)[0];
      require(fabsf(r - q.expect * 60 / 255.f) < 2e-3f,
              fmt(@"level(%g) with lod clamp [%g,%g]: got level value %.0f expected level %d", q.lod, q.minC, q.maxC, r * 255 / 60, q.expect));
    }
    // comparación de profundidad: textura a 0.5 por limpieza de un pase de render
    auto dt = tex(MTLPixelFormatDepth32Float, 4, 4, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    auto cs = sampler(MTLSamplerMinMagFilterNearest, MTLSamplerAddressModeClampToEdge, ^(MTLSamplerDescriptor *sd) {
      sd.compareFunction = MTLCompareFunctionLess;
    });
    float refs[2] = {0.25f, 0.75f};
    auto o = buf(8);
    auto c = cmd(@"compare sampler");
    auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.depthAttachment.texture = dt;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionStore;
    rp.depthAttachment.clearDepth = 0.5;
    [[c renderCommandEncoderWithDescriptor:rp] endEncoding];
    auto e = [c computeCommandEncoder];
    [e setTexture:dt atIndex:0];
    [e setSamplerState:cs atIndex:0];
    [e setBuffer:o offset:0 atIndex:0];
    [e setBytes:refs length:8 atIndex:1];
    dispatch1(e, pc, 2);
    [e endEncoding];
    done(c);
    float *r = (float *)o.contents;
    require(r[0] == 1.0f && r[1] == 0.0f, fmt(@"sample_compare Less against 0.5: ref 0.25 gave %g (expected 1), ref 0.75 gave %g (expected 0)", r[0], r[1]));
    return @"4 address modes incl. border colour, LOD min/max clamp, depth compare sampler";
  });
  reg("tests", "cube_and_volume_textures", [] {
    auto l = lib(@"textures2");
    auto pc = cps(fn(l, @"cubeSample")), pv = cps(fn(l, @"volumeRead"));
    auto s = sampler(MTLSamplerMinMagFilterNearest, MTLSamplerAddressModeClampToEdge);
    auto cd = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm size:4 mipmapped:NO];
    cd.usage = MTLTextureUsageShaderRead;
    cd.storageMode = hostTexStorage();
    auto ct = [dev newTextureWithDescriptor:cd];
    require(ct != nil, @"cube texture failed");
    for (NSUInteger f = 0; f < 6; f++) {
      uint8_t px[64];
      for (int i = 0; i < 16; i++) {
        px[i * 4] = uint8_t(f * 40);
        px[i * 4 + 1] = uint8_t(255 - f * 40);
        px[i * 4 + 2] = 17;
        px[i * 4 + 3] = 255;
      }
      [ct replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 slice:f withBytes:px bytesPerRow:16 bytesPerImage:64];
    }
    auto vd = [MTLTextureDescriptor new];
    vd.textureType = MTLTextureType3D;
    vd.pixelFormat = MTLPixelFormatR8Unorm;
    vd.width = vd.height = vd.depth = 4;
    vd.usage = MTLTextureUsageShaderRead;
    vd.storageMode = hostTexStorage();
    auto vt = [dev newTextureWithDescriptor:vd];
    require(vt != nil, @"3D texture failed");
    uint8_t vox[64];
    for (int i = 0; i < 64; i++) vox[i] = uint8_t(i * 3);
    [vt replaceRegion:MTLRegionMake3D(0, 0, 0, 4, 4, 4) mipmapLevel:0 slice:0 withBytes:vox bytesPerRow:4 bytesPerImage:16];
    auto oc = buf(6 * 16), ov = buf(128 * 16);
    auto c = cmd(@"cube and volume");
    auto e = [c computeCommandEncoder];
    [e setTexture:ct atIndex:0];
    [e setSamplerState:s atIndex:0];
    [e setBuffer:oc offset:0 atIndex:0];
    dispatch1(e, pc, 6);
    [e setTexture:vt atIndex:0];
    [e setBuffer:ov offset:0 atIndex:0];
    dispatch1(e, pv, 64);
    [e endEncoding];
    done(c);
    static const char *faces[] = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
    for (int f = 0; f < 6; f++) {
      simd_float4 g = ((simd_float4 *)oc.contents)[f], ex = simd_make_float4(f * 40 / 255.f, (255 - f * 40) / 255.f, 17 / 255.f, 1);
      require(simd_reduce_max(simd_abs(g - ex)) < 2e-3f, fmt(@"cube face %s: got %.3f,%.3f expected %.3f,%.3f", faces[f], g[0], g[1], ex[0], ex[1]));
    }
    for (int i = 0; i < 64; i++) {
      float ex = i * 3 / 255.f, rd = ((simd_float4 *)ov.contents)[i * 2][0], sm = ((simd_float4 *)ov.contents)[i * 2 + 1][0];
      require(fabsf(rd - ex) < 2e-3f && fabsf(sm - ex) < 2e-3f, fmt(@"3D texel %d: read %.4f sample %.4f expected %.4f", i, rd, sm, ex));
    }
    return @"6 cube faces by direction; 4x4x4 volume by read and by sample";
  });
  reg("tests", "visible_function_table", [] {
    if (!dev.supportsFunctionPointers) skip(@"function pointers not advertised");
    auto l = lib(@"visible");
    auto caller = fn(l, @"visibleCaller"), f1 = fn(l, @"visDouble"), f2 = fn(l, @"visSquarePlusOne");
    auto cd = [MTLComputePipelineDescriptor new];
    cd.computeFunction = caller;
    auto lf = [MTLLinkedFunctions linkedFunctions];
    lf.functions = @[ f1, f2 ];
    cd.linkedFunctions = lf;
    NSError *er = nil;
    double t = nowMs();
    auto p = [dev newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&er];
    notePipeline(@"compute+linked", @[ @"visibleCaller", @"visDouble", @"visSquarePlusOne" ], nowMs() - t);
    require(p != nil, err(er));
    auto td = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
    td.functionCount = 2;
    auto vt = [p newVisibleFunctionTableWithDescriptor:td];
    require(vt != nil, @"visible function table failed");
    [vt setFunction:[p functionHandleWithFunction:f1] atIndex:0];
    [vt setFunction:[p functionHandleWithFunction:f2] atIndex:1];
    const uint32_t n = 1024;
    auto a = buf(n * 4), b = buf(n * 4);
    for (uint32_t i = 0; i < n; i++) ((float *)a.contents)[i] = float(i % 50) * 0.5f;
    auto c = cmd(@"visible functions");
    auto e = [c computeCommandEncoder];
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:b offset:0 atIndex:1];
    [e setVisibleFunctionTable:vt atBufferIndex:2];
    dispatch1(e, p, n);
    [e endEncoding];
    done(c);
    for (uint32_t i = 0; i < n; i++) {
      float x = ((float *)a.contents)[i], ex = i % 2 ? x * x + 1 : x * 2, g = ((float *)b.contents)[i];
      require(g == ex, fmt(@"index %u: got %g expected %g", i, g, ex));
    }
    return @"two visible functions called through a table, 1024 exact";
  });
  reg("tests", "binary_archive", [] {
    auto f = fn(lib(@"core"), @"integerOracle");
    NSError *er = nil;
    auto ad = [MTLBinaryArchiveDescriptor new];
    auto a = [dev newBinaryArchiveWithDescriptor:ad error:&er];
    require(a != nil, fmt(@"newBinaryArchive: %@", err(er)));
    auto cd = [MTLComputePipelineDescriptor new];
    cd.computeFunction = f;
    double t = nowMs();
    require([a addComputePipelineFunctionsWithDescriptor:cd error:&er], fmt(@"addComputePipelineFunctions: %@", err(er)));
    metric(@"add_ms", nowMs() - t);
    NSURL *url = [NSURL fileURLWithPath:[outBase stringByAppendingString:@".archive.bin"]];
    [[NSFileManager defaultManager] removeItemAtURL:url error:nil];
    require([a serializeToURL:url error:&er], fmt(@"serializeToURL: %@", err(er)));
    NSNumber *size = nil;
    [url getResourceValue:&size forKey:NSURLFileSizeKey error:nil];
    metric(@"archive_bytes", size.doubleValue);
    ad.url = url;
    auto a2 = [dev newBinaryArchiveWithDescriptor:ad error:&er];
    require(a2 != nil, fmt(@"reloading the archive: %@", err(er)));
    cd.binaryArchives = @[ a2 ];
    t = nowMs();
    auto p = [dev newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&er];
    double withArchive = nowMs() - t;
    notePipeline(@"compute+archive", @[ @"integerOracle" ], withArchive);
    require(p != nil, err(er));
    metric(@"pipeline_with_archive_ms", withArchive);
    t = nowMs();
    NSError *miss = nil;
    auto strict = [dev newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&miss];
    metric(@"strict_lookup_ms", nowMs() - t);
    metric(@"archive_hit", strict != nil);
    auto in = buf(N * 4), out = buf(N * 4);
    for (uint32_t i = 0; i < N; i++) ((uint32_t *)in.contents)[i] = i * 2654435761u;
    auto c = cmd(@"archive pipeline");
    auto e = [c computeCommandEncoder];
    [e setBuffer:in offset:0 atIndex:0];
    [e setBuffer:out offset:0 atIndex:1];
    dispatch1(e, p, N);
    [e endEncoding];
    done(c);
    checkU(out, N, [](uint32_t i) { return refInt(i * 2654435761u); });
    [[NSFileManager defaultManager] removeItemAtURL:url error:nil];
    return fmt(@"archive serialized (%@ bytes) and reloaded; pipeline from it correct; FailOnBinaryArchiveMiss %@", size ?: @"?",
               strict ? @"found it (real binary)" : fmt(@"missed (%@)", err(miss)));
  });
}
