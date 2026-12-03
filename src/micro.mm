// MetalTest - microbenchmarks: cada uno aísla un coste del driver y comprueba su resultado
// (incluido desde main.mm)

static NSUInteger mq(NSUInteger full, NSUInteger quick) { return opt.microQuick ? quick : full; }
static uint64_t statSeed() { return opt.seedGiven ? opt.seed : 1; }
static NSDictionary *summ(const std::vector<double> &v) { return summaryDict(mt::summarize(v, statSeed())); }
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return mt::percentile_sorted(v, 0.5);
}

// Repite `enc` en command buffers propios: uno de calentamiento y `reps` medidos. Tiempo de GPU (GPUStart/EndTime);
// si el driver no lo da, tiempo de pared desde commit hasta el aviso de fin, y lo dice.
struct Timed {
  std::vector<double> ms;
  bool wall = false;
};
static Timed timedRuns(int reps, NSString *label, std::function<void(id<MTLCommandBuffer>)> enc) {
  Timed r;
  for (int k = -1; k < reps; k++) @autoreleasepool {
      auto c = cmd(label);
      enc(c);
      double t = nowMs();
      double g = done(c);
      t = nowMs() - t;
      if (k < 0) continue;
      if (g <= 0) r.wall = true;
      r.ms.push_back(g > 0 ? g : t);
    }
  if (r.wall) metricObj(fmt(@"%@_timing", label), @"wall clock: the driver gave no GPUStartTime/GPUEndTime");
  return r;
}
static double rate(double units, const Timed &t) { return units / (median(t.ms) / 1000.0); }

static void registerMicro() {
  // ---- envío ------------------------------------------------------------------------------------------------------
  reg("micro", "micro_cb_roundtrip", [] {
    auto p = cps(fn(lib(@"micro"), @"microNop"));
    auto o = buf(4096);
    const int n = (int)mq(2000, 200);
    std::vector<double> empty, tiny, tinyGpu;
    uint32_t k = 0;
    for (int i = -20; i < n; i++) @autoreleasepool {
        double t = nowMs();
        done(cmd(@"empty"));
        if (i >= 0) empty.push_back((nowMs() - t) * 1000);
      }
    for (int i = -20; i < n; i++) @autoreleasepool {
        k = uint32_t(i + 100);
        auto c = cmd(@"tiny");
        auto e = [c computeCommandEncoder];
        [e setBuffer:o offset:0 atIndex:0];
        [e setBytes:&k length:4 atIndex:1];
        dispatch1(e, p, 64);
        [e endEncoding];
        double t = nowMs();
        double g = done(c);
        if (i >= 0) {
          tiny.push_back((nowMs() - t) * 1000);
          if (g > 0) tinyGpu.push_back(g * 1000);
        }
      }
    checkU(o, 64, [=](uint32_t i) { return k + i; });
    metricObj(@"empty_cb_roundtrip_us", summ(empty));
    metricObj(@"one_dispatch_roundtrip_us", summ(tiny));
    metricObj(@"one_dispatch_gpu_us", summ(tinyGpu));
    metric(@"empty_cb_roundtrip_us_p50", median(empty));
    metric(@"one_dispatch_roundtrip_us_p50", median(tiny));
    return fmt(@"commit to completion handler: empty %.1f us, one dispatch %.1f us (p50 of %d)", median(empty), median(tiny), n);
  });
  reg("micro", "micro_cb_throughput", [] {
    auto p = cps(fn(lib(@"micro"), @"microNop"));
    auto o = buf(4096);
    const int n = (int)mq(5000, 500);
    std::vector<double> runs;
    dispatch_semaphore_t last = nil;
    id<MTLCommandBuffer> lastCb = nil;
    uint32_t k = 0;
    for (int r = 0; r < 3; r++) {
      double t = nowMs();
      for (int i = 0; i < n; i++) @autoreleasepool {
          k = uint32_t(r * n + i);
          auto c = cmd(@"throughput");
          auto e = [c computeCommandEncoder];
          [e setBuffer:o offset:0 atIndex:0];
          [e setBytes:&k length:4 atIndex:1];
          dispatch1(e, p, 64);
          [e endEncoding];
          if (i == n - 1) {
            lastCb = c;
            last = commitWithSignal(c);
          } else
            [c commit];
        }
      wait(lastCb, last);
      runs.push_back(double(n) / ((nowMs() - t) / 1000.0));
    }
    checkU(o, 64, [=](uint32_t i) { return k + i; });
    metric(@"command_buffers_per_s", median(runs));
    metricObj(@"command_buffers_per_s_runs", @[ num(runs[0]), num(runs[1]), num(runs[2]) ]);
    return fmt(@"%.0f command buffers/s (one small dispatch each, %d per run, median of 3)", median(runs), n);
  });
  reg("micro", "micro_dispatch_overhead", [] {
    auto p = cps(fn(lib(@"micro"), @"microNop"));
    auto o = buf(4096);
    const uint32_t d = (uint32_t)mq(20000, 2000);
    NSMutableString *out = [NSMutableString string];
    for (int conc = 0; conc < 2; conc++) {
      std::vector<double> enc;
      auto t = timedRuns(5, conc ? @"dispatch_concurrent" : @"dispatch_serial", [&](id<MTLCommandBuffer> c) {
        double t0 = nowMs();
        auto e = conc ? [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [c computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setBuffer:o offset:0 atIndex:0];
        for (uint32_t i = 0; i < d; i++) {
          [e setBytes:&i length:4 atIndex:1];
          [e dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [e endEncoding];
        enc.push_back((nowMs() - t0) * 1000.0 / d);
      });
      double gpuUs = median(t.ms) * 1000.0 / d;
      NSString *k = conc ? @"concurrent" : @"serial";
      metric(fmt(@"%@_gpu_us_per_dispatch", k), gpuUs);
      metric(fmt(@"%@_cpu_encode_us_per_dispatch", k), median(enc));
      [out appendFormat:@"%@%@: GPU %.2f us, CPU encode %.2f us per dispatch", conc ? @"; " : @"", k, gpuUs, median(enc)];
      // en serie el último dispatch gana; a la vez cualquiera, pero siempre uno entero
      auto v = (uint32_t *)o.contents;
      uint32_t base = v[0];
      for (uint32_t i = 0; i < 64; i++) require(v[i] == base + i && base < d, fmt(@"%@: slot %u holds %u (dispatch base %u)", k, i, v[i], base));
      if (!conc) require(base == d - 1, fmt(@"serial: last dispatch should win, base %u", base));
    }
    return fmt(@"%u dispatches of 64 threads: %@", d, out);
  });
  reg("micro", "micro_draw_overhead", [] {
    auto l = lib(@"micro");
    auto mk = [&](NSString *frag, bool blend) {
      auto d = [MTLRenderPipelineDescriptor new];
      d.vertexFunction = fn(l, @"microVert");
      d.fragmentFunction = fn(l, frag);
      d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
      d.colorAttachments[0].blendingEnabled = blend;
      return rps(d);
    };
    auto pa = mk(@"microFrag", false), pb = mk(@"microFrag", true), pt = mk(@"microFragTex", false);
    auto t0 = tex(MTLPixelFormatRGBA8Unorm, 4, 4, MTLTextureUsageShaderRead, 1, hostTexStorage());
    auto t1 = tex(MTLPixelFormatRGBA8Unorm, 4, 4, MTLTextureUsageShaderRead, 1, hostTexStorage());
    uint8_t px[64];
    memset(px, 200, sizeof px);
    [t0 replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:px bytesPerRow:16];
    [t1 replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:px bytesPerRow:16];
    auto rt = tex(MTLPixelFormatRGBA8Unorm, 256, 256, MTLTextureUsageRenderTarget);
    const uint32_t d = (uint32_t)mq(20000, 2000);
    simd_float4 color = {0, 1, 0, 1};
    NSMutableString *out = [NSMutableString string];
    const char *modes[] = {"same_pso", "pso_switch", "texture_switch"};
    for (int m = 0; m < 3; m++) {
      std::vector<double> enc;
      id<MTLBuffer> rb = nil;
      auto t = timedRuns(5, @(modes[m]), [&](id<MTLCommandBuffer> c) {
        double s = nowMs();
        auto e = [c renderCommandEncoderWithDescriptor:pass(rt)];
        [e setFragmentBytes:&color length:16 atIndex:0];
        if (m != 1) [e setRenderPipelineState:m == 2 ? pt : pa];
        for (uint32_t i = 0; i < d; i++) {
          simd_float4 r = {-1.0f + float(i % 128) / 64.0f, -1.0f + float((i / 128) % 128) / 64.0f, 1.0f / 64.0f, 1.0f / 64.0f};
          if (m == 1) [e setRenderPipelineState:(i & 1) ? pb : pa];
          if (m == 2) [e setFragmentTexture:(i & 1) ? t1 : t0 atIndex:0];
          [e setVertexBytes:&r length:16 atIndex:0];
          [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [e endEncoding];
        enc.push_back((nowMs() - s) * 1000.0 / d);
        rb = readback(c, rt);
      });
      double gpuUs = median(t.ms) * 1000.0 / d;
      metric(fmt(@"%s_gpu_us_per_draw", modes[m]), gpuUs);
      metric(fmt(@"%s_cpu_encode_us_per_draw", modes[m]), median(enc));
      [out appendFormat:@"%@%s: GPU %.2f us, CPU %.2f us", m ? @"; " : @"", modes[m], gpuUs, median(enc)];
      // el primer triángulo cubre el píxel (0,255) (abajo a la izquierda)
      auto v = (const uint8_t *)rb.contents + 255 * rowBytes(256, 4);
      int eg = m == 2 ? 200 : 255;
      require(abs(v[1] - eg) <= 1, fmt(@"%s: bottom-left pixel G=%d expected %d", modes[m], v[1], eg));
    }
    return fmt(@"%u small triangles per pass: %@", d, out);
  });
  // ---- ancho de banda y ALU ---------------------------------------------------------------------------------------
  reg("micro", "micro_bandwidth", [] {
    const NSUInteger mb = mq(256, 32), bytes = mb << 20;
    const int reps = (int)mq(8, 3);
    auto a = buf(bytes, MTLResourceStorageModePrivate), b = buf(bytes, MTLResourceStorageModePrivate);
    auto host = buf(bytes, MTLResourceStorageModeShared), back = buf(bytes, MTLResourceStorageModeShared);
    auto hv = (uint32_t *)host.contents;
    for (NSUInteger i = 0; i < bytes / 4; i++) hv[i] = uint32_t(i * 2654435761u);
    double gb = double(bytes) / 1e9;
    auto up = timedRuns(reps, @"upload", [&](id<MTLCommandBuffer> c) {
      auto e = [c blitCommandEncoder];
      [e copyFromBuffer:host sourceOffset:0 toBuffer:a destinationOffset:0 size:bytes];
      [e endEncoding];
    });
    auto cp = timedRuns(reps, @"copy", [&](id<MTLCommandBuffer> c) {
      auto e = [c blitCommandEncoder];
      [e copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:bytes];
      [e endEncoding];
    });
    auto down = timedRuns(reps, @"readback", [&](id<MTLCommandBuffer> c) {
      auto e = [c blitCommandEncoder];
      [e copyFromBuffer:b sourceOffset:0 toBuffer:back destinationOffset:0 size:bytes];
      [e endEncoding];
    });
    auto bv = (uint32_t *)back.contents;
    for (NSUInteger i = 0; i < bytes / 4; i += 4099) require(bv[i] == hv[i], fmt(@"upload/copy/readback word %lu wrong", (unsigned long)i));
    auto fill = timedRuns(reps, @"fill", [&](id<MTLCommandBuffer> c) {
      auto e = [c blitCommandEncoder];
      [e fillBuffer:b range:NSMakeRange(0, bytes) value:0xA5];
      [e endEncoding];
    });
    auto p = cps(fn(lib(@"micro"), @"microCopy4"));
    auto comp = timedRuns(reps, @"compute_copy", [&](id<MTLCommandBuffer> c) {
      auto e = [c computeCommandEncoder];
      [e setBuffer:a offset:0 atIndex:0];
      [e setBuffer:b offset:0 atIndex:1];
      dispatch1(e, p, bytes / 16, 256);
      [e endEncoding];
    });
    auto c = cmd(@"bandwidth check");
    auto e = [c blitCommandEncoder];
    [e copyFromBuffer:b sourceOffset:0 toBuffer:back destinationOffset:0 size:bytes];
    [e endEncoding];
    done(c);
    auto fv = (float *)back.contents, af = (float *)host.contents;
    for (NSUInteger i = 0; i < bytes / 4; i += 4099) {
      float ex = af[i] * 2.0f + 1.0f, g = fv[i];
      require(g == ex || (std::isnan(g) && std::isnan(ex)), fmt(@"compute copy float %lu: got %g expected %g", (unsigned long)i, g, ex));
    }
    double r[5] = {rate(gb, up), rate(gb, down), rate(2 * gb, cp), rate(gb, fill), rate(2 * gb, comp)};
    metric(@"upload_host_to_vram_gbps", r[0]);
    metric(@"readback_vram_to_host_gbps", r[1]);
    metric(@"blit_copy_vram_gbps_read_plus_write", r[2]);
    metric(@"blit_fill_vram_gbps", r[3]);
    metric(@"compute_copy_vram_gbps_read_plus_write", r[4]);
    return fmt(@"%lu MB: upload %.1f GB/s, readback %.1f, VRAM copy %.1f (read+write), fill %.1f, compute copy %.1f", (unsigned long)mb, r[0], r[1],
               r[2], r[3], r[4]);
  });
  reg("micro", "micro_alu", [] {
    auto l = lib(@"micro");
    auto p32 = cps(fn(l, @"microFma32")), p16 = cps(fn(l, @"microFma16")), pi = cps(fn(l, @"microInt32"));
    const uint32_t n = (uint32_t)mq(1 << 20, 1 << 17), iters = (uint32_t)mq(4096, 1024);
    auto o = buf(n * 4);
    auto run = [&](id<MTLComputePipelineState> p, NSString *label) {
      return timedRuns(3, label, [&](id<MTLCommandBuffer> c) {
        auto e = [c computeCommandEncoder];
        [e setBuffer:o offset:0 atIndex:0];
        [e setBytes:&iters length:4 atIndex:1];
        dispatch1(e, p, n, 256);
        [e endEncoding];
      });
    };
    auto t32 = run(p32, @"fp32");
    // referencia: fma de verdad (una sola redondeada). Si el driver parte fma en mul+add el resultado se aparta un poco.
    int exact = 0, close = 0;
    for (uint32_t i = 0; i < n; i += n / 64) {
      const float a0 = float(i & 255u) * 1e-3f;
      float a[8] = {a0, a0 + 0.1f, a0 + 0.2f, a0 + 0.3f, a0 + 0.4f, a0 + 0.5f, a0 + 0.6f, a0 + 0.7f};
      for (uint32_t k = 0; k < iters; k++)
        for (int j = 0; j < 8; j++) a[j] = fmaf(a[j], 0.9999f, 0.0001f);
      float ref = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])), g = ((float *)o.contents)[i];
      exact += g == ref;
      close += fabsf(g - ref) <= 1e-3f * fabsf(ref);
    }
    require(close == 64, fmt(@"FP32 chains off by more than 0.1%% in %d of 64 sampled threads", 64 - close));
    auto t16 = run(p16, @"fp16");
    for (uint32_t i = 0; i < n; i += n / 64) {
      float g = ((float *)o.contents)[i];
      require(std::isfinite(g) && g > 0 && g < 16, fmt(@"FP16 chain thread %u: %g out of range", i, g));
    }
    auto ti = run(pi, @"int32");
    for (uint32_t i = 0; i < n; i += n / 64) {
      uint32_t a[8], x = 0;
      for (uint32_t k = 0; k < 8; k++) a[k] = i + k;
      for (uint32_t k = 0; k < iters; k++)
        for (int j = 0; j < 8; j++) a[j] = a[j] * 1664525u + 1013904223u;
      for (int j = 0; j < 8; j++) x ^= a[j];
      require(((uint32_t *)o.contents)[i] == x, fmt(@"INT32 chain thread %u wrong", i));
    }
    double ops = double(n) * iters;
    double f32 = rate(ops * 8 * 2 / 1e9, t32), f16 = rate(ops * 8 * 2 / 1e9, t16), i32 = rate(ops * 8 / 1e9, ti);
    metric(@"fp32_gflops", f32);
    metric(@"fp16_gflops", f16);
    metric(@"int32_gmads_per_s", i32);
    metric(@"fp32_fma_exact_fraction", exact / 64.0);
    return fmt(@"FP32 %.0f GFLOPS (fma %@), FP16 %.0f GFLOPS, INT32 %.0f G mad/s", f32,
               exact == 64 ? @"fused, bit-exact" : fmt(@"not bit-exact in %d/64: split into mul+add?", 64 - exact), f16, i32);
  });
  // ---- unidades fijas ---------------------------------------------------------------------------------------------
  reg("micro", "micro_texture_sample", [] {
    auto p = cps(fn(lib(@"micro"), @"microSample"));
    const uint32_t w = (uint32_t)mq(2048, 512);
    auto t = tex(MTLPixelFormatRGBA8Unorm, w, w, MTLTextureUsageShaderRead);
    auto src = buf(w * w * 4);
    memset(src.contents, 0x80, w * w * 4);
    auto c = cmd(@"texture fill");
    auto bl = [c blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:0 sourceBytesPerRow:w * 4 sourceBytesPerImage:w * w * 4 sourceSize:MTLSizeMake(w, w, 1) toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [bl endEncoding];
    done(c);
    auto s = sampler(MTLSamplerMinMagFilterLinear, MTLSamplerAddressModeRepeat);
    auto o = buf(w * w * 4);
    auto tm = timedRuns(5, @"sample", [&](id<MTLCommandBuffer> c) {
      auto e = [c computeCommandEncoder];
      [e setTexture:t atIndex:0];
      [e setSamplerState:s atIndex:0];
      [e setBuffer:o offset:0 atIndex:0];
      [e setBytes:&w length:4 atIndex:1];
      dispatch2(e, p, w, w);
      [e endEncoding];
    });
    float ex = 16 * 4 * (128 / 255.0f);
    for (uint32_t i = 0; i < w * w; i += 9973) {
      float g = ((float *)o.contents)[i];
      require(fabsf(g - ex) < 1e-3f * ex, fmt(@"sample sum at %u: got %g expected %g", i, g, ex));
    }
    double gs = rate(double(w) * w * 16 / 1e9, tm);
    metric(@"bilinear_gsamples_per_s", gs);
    return fmt(@"%.1f G bilinear RGBA8 samples/s (%ux%u, 16 per thread)", gs, w, w);
  });
  reg("micro", "micro_fillrate", [] {
    auto l = lib(@"micro");
    const NSUInteger w = mq(3840, 1280), h = mq(2160, 720);
    const int layers = (int)mq(100, 20);
    NSMutableString *out = [NSMutableString string];
    struct F {
      MTLPixelFormat f;
      const char *name;
      NSUInteger bpp;
    } fs[] = {{MTLPixelFormatRGBA8Unorm, "rgba8", 4}, {MTLPixelFormatRGBA16Float, "rgba16f", 8}};
    simd_float4 col = {0.5f, 0.25f, 0.125f, 1.0f};
    for (auto &f : fs)
      for (int blend = 0; blend < 2; blend++) {
        auto d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = fn(l, @"microFull");
        d.fragmentFunction = fn(l, @"microSolid");
        d.colorAttachments[0].pixelFormat = f.f;
        if (blend) {
          d.colorAttachments[0].blendingEnabled = YES;
          d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
          d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        }
        auto p = rps(d);
        auto rt = tex(f.f, w, h, MTLTextureUsageRenderTarget);
        auto small = buf(256 * 4);
        auto tm = timedRuns(3, fmt(@"fill_%s%s", f.name, blend ? "_blend" : ""), [&](id<MTLCommandBuffer> c) {
          auto e = [c renderCommandEncoderWithDescriptor:pass(rt)];
          [e setRenderPipelineState:p];
          [e setFragmentBytes:&col length:16 atIndex:0];
          for (int k = 0; k < layers; k++) [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
          [e endEncoding];
          auto b = [c blitCommandEncoder];
          [b copyFromTexture:rt sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(w / 2, h / 2, 0) sourceSize:MTLSizeMake(1, 1, 1) toBuffer:small destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:256];
          [b endEncoding];
        });
        if (f.bpp == 4) {
          auto v = (const uint8_t *)small.contents;
          require(abs(v[0] - 128) <= 1 && abs(v[1] - 64) <= 1 && abs(v[2] - 32) <= 1, fmt(@"%s centre pixel %d,%d,%d", f.name, v[0], v[1], v[2]));
        } else {
          auto v = (const uint16_t *)small.contents;
          require(h2f(v[0]) == 0.5f && h2f(v[1]) == 0.25f && h2f(v[2]) == 0.125f, fmt(@"%s centre pixel %g,%g,%g", f.name, h2f(v[0]), h2f(v[1]), h2f(v[2])));
        }
        double gp = rate(double(w) * h * layers / 1e9, tm);
        metric(fmt(@"%s%s_gpixels_per_s", f.name, blend ? "_blend" : ""), gp);
        [out appendFormat:@"%@%s%s %.1f", out.length ? @", " : @"", f.name, blend ? "+blend" : "", gp];
      }
    return fmt(@"Gpixels/s at %lux%lu, %d full-screen layers: %@", (unsigned long)w, (unsigned long)h, layers, out);
  });
  reg("micro", "micro_threadgroup_memory", [] {
    auto p = cps(fn(lib(@"micro"), @"microTg"));
    if (p.maxTotalThreadsPerThreadgroup < 256) skip(@"microTg needs 256 threads per threadgroup");
    const uint32_t groups = (uint32_t)mq(8192, 1024), iters = (uint32_t)mq(1024, 256);
    auto o = buf(groups * 256 * 4);
    auto tm = timedRuns(3, @"threadgroup", [&](id<MTLCommandBuffer> c) {
      auto e = [c computeCommandEncoder];
      [e setComputePipelineState:p];
      [e setBuffer:o offset:0 atIndex:0];
      [e setBytes:&iters length:4 atIndex:1];
      [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e endEncoding];
    });
    for (uint32_t g = 0; g < groups; g += groups / 8)
      for (uint32_t li = 0; li < 256; li += 37) {
        float acc = 0;
        for (uint32_t k = 0; k < iters; k++) acc += float((li + k * 33u) & 255u);
        float got = ((float *)o.contents)[g * 256 + li];
        require(got == acc, fmt(@"group %u thread %u: got %g expected %g", g, li, got, acc));
      }
    double r = rate(double(groups) * 256 * iters / 1e9, tm);
    metric(@"threadgroup_greads_per_s", r);
    return fmt(@"%.0f G threadgroup float reads/s", r);
  });
  reg("micro", "micro_atomics", [] {
    auto p = cps(fn(lib(@"micro"), @"microAtomic"));
    const uint32_t n = (uint32_t)mq(1 << 22, 1 << 19);
    auto c = buf(1024 * 4);
    NSMutableString *out = [NSMutableString string];
    for (uint32_t spread : {1u, 32u, 1024u}) {
      auto tm = timedRuns(3, fmt(@"atomic_spread_%u", spread), [&](id<MTLCommandBuffer> cb) {
        auto b = [cb blitCommandEncoder];
        [b fillBuffer:c range:NSMakeRange(0, 4096) value:0];
        [b endEncoding];
        auto e = [cb computeCommandEncoder];
        [e setBuffer:c offset:0 atIndex:0];
        [e setBytes:&spread length:4 atIndex:1];
        dispatch1(e, p, n, 256);
        [e endEncoding];
      });
      uint64_t sum = 0;
      for (uint32_t i = 0; i < spread; i++) sum += ((uint32_t *)c.contents)[i];
      require(sum == n, fmt(@"spread %u: counted %llu of %u", spread, (unsigned long long)sum, n));
      double r = rate(double(n) / 1e9, tm);
      metric(fmt(@"atomic_add_g_per_s_spread_%u", spread), r);
      [out appendFormat:@"%@%u address%@ %.2f", out.length ? @", " : @"", spread, spread == 1 ? @"" : @"es", r];
    }
    return fmt(@"G atomic adds/s: %@", out);
  });
  // ---- CPU <-> GPU ------------------------------------------------------------------------------------------------
  reg("micro", "micro_shared_roundtrip", [] {
    auto p = cps(fn(lib(@"micro"), @"microSum"));
    NSMutableString *out = [NSMutableString string];
    for (NSUInteger kb : {64ul, 1024ul, 16384ul}) {
      NSUInteger bytes = kb * 1024, n = bytes / 16;
      auto a = buf(bytes), total = buf(4);
      auto v = (uint32_t *)a.contents;
      std::vector<double> rt;
      for (int r = -3; r < (int)mq(50, 10); r++) @autoreleasepool {
          double t = nowMs();
          uint32_t sum = 0;
          for (NSUInteger i = 0; i < n * 4; i++) {
            v[i] = uint32_t(i * 7 + r);
            sum += v[i];
          }
          *(uint32_t *)total.contents = 0;
          auto c = cmd(@"shared roundtrip");
          auto e = [c computeCommandEncoder];
          [e setBuffer:a offset:0 atIndex:0];
          [e setBuffer:total offset:0 atIndex:1];
          dispatch1(e, p, n, 256);
          [e endEncoding];
          done(c);
          uint32_t got = *(uint32_t *)total.contents;
          if (r >= 0) rt.push_back(nowMs() - t);
          require(got == sum, fmt(@"%lu KB round %d: GPU sum %u, CPU sum %u (stale or partial read of shared memory)", (unsigned long)kb, r, got, sum));
        }
      metricObj(fmt(@"roundtrip_%luKB_ms", (unsigned long)kb), summ(rt));
      [out appendFormat:@"%@%lu KB %.3f ms", out.length ? @", " : @"", (unsigned long)kb, median(rt)];
    }
    return fmt(@"CPU writes, GPU sums, CPU reads (p50): %@", out);
  });
  reg("micro", "micro_texture_upload", [] {
    const NSUInteger w = mq(4096, 1024);
    const NSUInteger bytes = w * w * 4;
    std::vector<uint8_t> img(bytes);
    for (NSUInteger i = 0; i < bytes; i++) img[i] = uint8_t(i * 31 + (i >> 12));
    auto ht = tex(MTLPixelFormatRGBA8Unorm, w, w, MTLTextureUsageShaderRead, 1, hostTexStorage());
    std::vector<double> repl;
    for (int r = -1; r < 5; r++) {
      double t = nowMs();
      [ht replaceRegion:MTLRegionMake2D(0, 0, w, w) mipmapLevel:0 withBytes:img.data() bytesPerRow:w * 4];
      if (r >= 0) repl.push_back(nowMs() - t);
    }
    auto staging = buf(bytes);
    memcpy(staging.contents, img.data(), bytes);
    auto pt = tex(MTLPixelFormatRGBA8Unorm, w, w, MTLTextureUsageShaderRead);
    auto tm = timedRuns(5, @"blit_upload", [&](id<MTLCommandBuffer> c) {
      auto e = [c blitCommandEncoder];
      [e copyFromBuffer:staging sourceOffset:0 sourceBytesPerRow:w * 4 sourceBytesPerImage:bytes sourceSize:MTLSizeMake(w, w, 1) toTexture:pt destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
      [e endEncoding];
    });
    auto c = cmd(@"upload check");
    auto rb = readback(c, pt);
    done(c);
    for (NSUInteger y = 0; y < w; y += 97)
      for (NSUInteger x = 0; x < w; x += 89) {
        auto g = (const uint8_t *)rb.contents + y * rowBytes(w, 4) + x * 4;
        auto ex = img.data() + (y * w + x) * 4;
        require(!memcmp(g, ex, 4), fmt(@"texel %lu,%lu differs after blit upload", (unsigned long)x, (unsigned long)y));
      }
    double gb = double(bytes) / 1e9, a = gb / (median(repl) / 1000.0), b = rate(gb, tm);
    metric(@"replace_region_gbps_cpu", a);
    metric(@"blit_buffer_to_texture_gbps", b);
    return fmt(@"%lux%lu RGBA8: replaceRegion %.2f GB/s (CPU time), buffer-to-texture blit %.2f GB/s (GPU time)", (unsigned long)w,
               (unsigned long)w, a, b);
  });
}
