// MetalTest - tiempo de compilación de pipelines, en frío y en caliente
// (incluido desde main.mm)
//
// Frío: cada pipeline lleva una constante `salt` nueva, así que no hay entrada en ninguna caché (las claves del driver
// incluyen los valores de las constantes). El salt sale de la semilla: con --seed fijo, una segunda ejecución mide la
// caché de disco del driver ("caliente entre procesos"); sin --seed cambia en cada ejecución y todo es frío.
// "specialize" es lo que tarda Metal en especializar la función (servicio de compilación de Apple);
// "pipeline" es lo que tarda el driver en crear el pipeline (AIR a NIR o SPIR-V, NAK, enlazado).

static uint32_t gSaltBase = 0, gSaltNext = 0;
static double gColdComputeMedian = NAN;
static uint32_t nextSalt() {
  if (!gSaltBase) {
    uint64_t s = opt.seedGiven ? opt.seed : (uint64_t(time(nullptr)) * 2654435761ull ^ uint64_t(getpid()) << 16 ^ nowNs());
    gSaltBase = uint32_t(s ^ (s >> 32)) | 1u;
  }
  return gSaltBase + 0x9E3779B9u * ++gSaltNext;
}
static MTLFunctionConstantValues *saltValues(uint32_t salt) {
  auto v = [MTLFunctionConstantValues new];
  [v setConstantValue:&salt type:MTLDataTypeUInt atIndex:0];
  return v;
}
static uint32_t compileRef(uint32_t in, uint32_t salt) {
  uint32_t x = in ^ salt;
  uint32_t a = x * 2654435761u, b = x + salt;
  for (uint32_t j = 0; j < 24u; j++) {
    if (((a >> (j & 31u)) & 1u) != 0u) {
      a = ((a << 3) | (a >> 29)) ^ (b + salt * j);
      b += a >> 5;
    } else {
      a = a * 1664525u + 1013904223u + salt;
      b ^= a << 7;
    }
    if ((salt & (1u << (j & 7u))) != 0u) b = b * 3u + j;
  }
  return a ^ b;
}
static void checkCompileKernel(id<MTLComputePipelineState> p, uint32_t salt) {
  const uint32_t n = 1024;
  auto in = buf(n * 4), out = buf(n * 4);
  for (uint32_t i = 0; i < n; i++) ((uint32_t *)in.contents)[i] = i * 0x01000193u + 7;
  auto c = cmd(@"compiled kernel check");
  auto e = [c computeCommandEncoder];
  [e setBuffer:in offset:0 atIndex:0];
  [e setBuffer:out offset:0 atIndex:1];
  dispatch1(e, p, n);
  [e endEncoding];
  done(c);
  for (uint32_t i = 0; i < n; i++) {
    uint32_t ex = compileRef(i * 0x01000193u + 7, salt), g = ((uint32_t *)out.contents)[i];
    require(g == ex, fmt(@"salt 0x%08x index %u: got 0x%08x expected 0x%08x", salt, i, g, ex));
  }
}
struct CompileTimes {
  std::vector<double> spec, pipe, total;
};
static id<MTLComputePipelineState> compileCompute(uint32_t salt, CompileTimes &t) {
  auto l = lib(@"compile");
  NSError *e = nil;
  double t0 = nowMs();
  id<MTLFunction> f = [l newFunctionWithName:@"compileKernel" constantValues:saltValues(salt) error:&e];
  double t1 = nowMs();
  require(f != nil, fmt(@"specialize compileKernel: %@", err(e)));
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
  double t2 = nowMs();
  require(p != nil, fmt(@"compute pipeline: %@", err(e)));
  notePipeline(@"compute", @[ @"compileKernel" ], t2 - t0);
  t.spec.push_back(t1 - t0);
  t.pipe.push_back(t2 - t1);
  t.total.push_back(t2 - t0);
  return p;
}
static id<MTLRenderPipelineState> compileRender(uint32_t salt, CompileTimes &t) {
  auto l = lib(@"compile");
  NSError *e = nil;
  double t0 = nowMs();
  id<MTLFunction> v = [l newFunctionWithName:@"compileVert"];
  id<MTLFunction> f = [l newFunctionWithName:@"compileFrag" constantValues:saltValues(salt) error:&e];
  double t1 = nowMs();
  require(v && f, fmt(@"specialize compileVert/compileFrag: %@", err(e)));
  auto d = [MTLRenderPipelineDescriptor new];
  d.vertexFunction = v;
  d.fragmentFunction = f;
  d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
  id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
  double t2 = nowMs();
  require(p != nil, fmt(@"render pipeline: %@", err(e)));
  notePipeline(@"render", @[ @"compileVert", @"compileFrag" ], t2 - t0);
  t.spec.push_back(t1 - t0);
  t.pipe.push_back(t2 - t1);
  t.total.push_back(t2 - t0);
  return p;
}
static NSData *renderImage(id<MTLRenderPipelineState> p) {
  auto t = tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget);
  auto c = cmd(@"compiled render check");
  auto e = [c renderCommandEncoderWithDescriptor:pass(t)];
  [e setRenderPipelineState:p];
  [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  [e endEncoding];
  auto b = readback(c, t);
  done(c);
  NSMutableData *d = [NSMutableData dataWithLength:32 * 32 * 4];
  int lo = 255, hi = 0;
  for (NSUInteger y = 0; y < 32; y++) {
    memcpy((uint8_t *)d.mutableBytes + y * 128, pixelAt(b, 0, y), 128);
    for (NSUInteger x = 0; x < 32; x++) {
      auto v = pixelAt(b, x, y);
      require(v[3] == 255, fmt(@"compiled fragment: pixel %lu,%lu alpha %d", (unsigned long)x, (unsigned long)y, v[3]));
      lo = std::min(lo, (int)v[0]);
      hi = std::max(hi, (int)v[0]);
    }
  }
  require(hi - lo > 10, @"compiled fragment produced a flat image");
  return d;
}
static void putTimes(NSString *k, const CompileTimes &t) {
  metricObj([k stringByAppendingString:@"_specialize_ms"], summ(t.spec));
  metricObj([k stringByAppendingString:@"_pipeline_ms"], summ(t.pipe));
  metricObj([k stringByAppendingString:@"_total_ms"], summ(t.total));
  metric([k stringByAppendingString:@"_pipeline_ms_p50"], median(t.pipe));
  metric([k stringByAppendingString:@"_total_ms_p50"], median(t.total));
}

static void registerCompile() {
  reg("compile", "compile_compute_cold_warm", [] {
    const int n = (int)mq(12, 4);
    CompileTimes cold, warm;
    std::vector<uint32_t> salts;
    for (int i = 0; i < n; i++) {
      uint32_t s = nextSalt();
      salts.push_back(s);
      auto p = compileCompute(s, cold);
      checkCompileKernel(p, s);
    }
    // otra vez las mismas constantes en este proceso: la caché del driver en memoria o en disco
    for (int i = 0; i < n; i++) {
      auto p = compileCompute(salts[i], warm);
      if (i == 0) checkCompileKernel(p, salts[i]);
    }
    putTimes(@"cold", cold);
    putTimes(@"warm", warm);
    gColdComputeMedian = median(cold.total);
    metric(@"salt_base", gSaltBase);
    return fmt(@"compute pipeline, p50 of %d: cold %.2f ms (driver %.2f), same constants again %.2f ms (driver %.2f); %@", n, median(cold.total),
               median(cold.pipe), median(warm.total), median(warm.pipe),
               opt.seedGiven ? @"fixed --seed: a second run measures the disk cache" : @"new constants every run: cold is really cold");
  });
  reg("compile", "compile_render_cold_warm", [] {
    const int n = (int)mq(8, 3);
    CompileTimes cold, warm;
    std::vector<uint32_t> salts;
    std::vector<NSData *> images;
    for (int i = 0; i < n; i++) {
      uint32_t s = nextSalt();
      salts.push_back(s);
      images.push_back(renderImage(compileRender(s, cold)));
    }
    for (int i = 0; i < n; i++) {
      auto p = compileRender(salts[i], warm);
      if (i < 2) require([renderImage(p) isEqualToData:images[i]], fmt(@"salt 0x%08x: the cached pipeline renders a different image", salts[i]));
    }
    putTimes(@"cold", cold);
    putTimes(@"warm", warm);
    return fmt(@"render pipeline (vertex + fragment), p50 of %d: cold %.2f ms (driver %.2f), again %.2f ms (driver %.2f); cached image identical",
               n, median(cold.total), median(cold.pipe), median(warm.total), median(warm.pipe));
  });
  reg("compile", "compile_parallel_async", [] {
    const int n = (int)mq(16, 6);
    auto l = lib(@"compile");
    std::vector<uint32_t> salts;
    NSMutableArray *fns = [NSMutableArray array];
    for (int i = 0; i < n; i++) {
      uint32_t s = nextSalt();
      salts.push_back(s);
      [fns addObject:fnc(l, @"compileKernel", saltValues(s))];
    }
    NSMutableArray *errors = [NSMutableArray array];
    std::vector<id<MTLComputePipelineState>> ps(n);
    auto *psp = ps.data();
    dispatch_group_t group = dispatch_group_create();
    double t0 = nowMs();
    for (int i = 0; i < n; i++) {
      dispatch_group_enter(group);
      [dev newComputePipelineStateWithFunction:fns[i]
                             completionHandler:^(id<MTLComputePipelineState> p, NSError *e) {
                               if (p) psp[i] = p;
                               else
                                 @synchronized(errors) {
                                   [errors addObject:err(e)];
                                 }
                               dispatch_group_leave(group);
                             }];
    }
    if (dispatch_group_wait(group, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(std::max(opt.timeoutMs, 60000.0) * 1e6))) != 0)
      hang(@"asynchronous pipeline creation");
    double wall = nowMs() - t0;
    notePipeline(@"compute async x n", @[ @"compileKernel" ], wall);
    require(errors.count == 0, [errors componentsJoinedByString:@"; "]);
    for (int i = 0; i < n; i++) checkCompileKernel(ps[i], salts[i]);
    metric(@"pipelines", n);
    metric(@"wall_ms", wall);
    metric(@"ms_per_pipeline", wall / n);
    double serial = std::isfinite(gColdComputeMedian) ? gColdComputeMedian * n : NAN;
    if (std::isfinite(serial)) metric(@"speedup_vs_serial_cold", serial / wall);
    return std::isfinite(serial) ? fmt(@"%d cold pipelines at once: %.1f ms (%.2f ms each); %.2fx faster than one after another", n, wall, wall / n,
                                       serial / wall)
                                 : fmt(@"%d cold pipelines at once: %.1f ms (%.2f ms each)", n, wall, wall / n);
  });
}
