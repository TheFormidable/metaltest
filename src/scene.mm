// MetalTest - la escena de la 0.1 medida como un juego: fotogramas en vuelo, tiempos por pase, ventana con vsync,
// varias ejecuciones con intervalo de confianza, capturas deterministas y comparación con una imagen de referencia
// (incluido desde main.mm)
//
// Las ejecuciones de FPS van siempre SIN marcas de tiempo por pase (no cuestan nada). Los tiempos por pase salen de una
// ejecución aparte y corta con el modo elegido (--pass-timing), que sí puede costar algo y se dice cuál fue.

struct SceneParams {
  uint32_t width, height, steps, iterations;
  float time;
  uint32_t objects, pad0, pad1;
};
static_assert(sizeof(SceneParams) == 32, "scene.metal Params");

enum { P_ANIMATE, P_FRACTAL, P_GEOMETRY, P_BLOOM, P_COMPOSITE, P_PRESENT, P_COUNT };
static const char *kPassNames[P_COUNT] = {"animate_compute", "fractal_mrt", "geometry_instanced", "bloom_compute", "composite", "present_copy"};
static const char kPassKind[P_COUNT] = {'c', 'r', 'r', 'c', 'r', 'b'};
enum TimingMode { TM_OFF, TM_STAGE, TM_ENCODER, TM_BLIT, TM_SPLIT };
static const char *kTimingNames[] = {"off", "stage_boundary_counters", "encoder_boundary_counters", "blit_boundary_counters",
                                     "split_command_buffers"};

struct FrameRec {
  long index = 0;
  int slot = 0, run = 0, thermal = 0;
  bool measured = false;
  TimingMode mode = TM_OFF;
  double cpuStart = NAN, encodeMs = NAN, drawableWaitMs = NAN, commitAt = NAN, completeAt = NAN;  // ms de reloj
  double gpuStart = NAN, gpuEnd = NAN;                                                              // s (Metal)
  double pass[P_COUNT];        // ticks de GPU (contadores) o ms (split)
  double cpuMs = NAN;          // CPU del proceso (usuario + sistema) hasta el fotograma siguiente
  double presentedAt = NAN;    // s; 0 = no se mostró
  FrameRec() {
    for (auto &p : pass) p = NAN;
  }
};
struct SceneSlot {
  id<MTLBuffer> ob;
  id<MTLTexture> hdr, aux, bright, depth, final;
  id<MTLCounterSampleBuffer> sb;
};
// Keeps the real render target at the selected resolution even if the window is resized.
@interface MAViewport : NSView
@property(nonatomic,strong) NSView *canvas;
@property(nonatomic,strong) NSTextField *hud;
@property(nonatomic) CGFloat renderAspect;
@end
@implementation MAViewport
- (void)layout {
  [super layout];
  NSRect b = self.bounds;
  CGFloat bar = 42;
  CGFloat w = b.size.width, h = std::max<CGFloat>(1, b.size.height - bar);
  CGFloat cw = std::min(w, h * self.renderAspect), ch = cw / self.renderAspect;
  self.canvas.frame = NSMakeRect((w-cw)/2, (h-ch)/2, cw, ch);
  self.hud.frame = NSMakeRect(14, h+9, std::max<CGFloat>(1,w-28), 24);
}
@end

struct Scene {
  NSUInteger w = 0, h = 0;
  uint32_t steps = 0, iterations = 0, objects = 0;
  id<MTLRenderPipelineState> fractal, geo, comp;
  id<MTLComputePipelineState> anim, bloom;
  id<MTLDepthStencilState> ds;
  std::vector<SceneSlot> slots;
  bool canDraw = false, canDispatch = false, canBlit = false;
  NSWindow *win = nil;
  CAMetalLayer *layer = nil;
  NSTextField *hud = nil;
  std::atomic<long> liveCompleted{0};
  std::atomic<double> liveGpuMs{NAN};
  dispatch_semaphore_t inflight = nil;
  int inflightCount = 1;
  std::deque<FrameRec> recs;
  FrameRec *prev = nullptr;
  double prevCpu = 0;
  std::atomic<int> errors{0};
  NSString *firstError = nil;
};

static id<MTLCommandBuffer> sceneCB(NSString *label) {
  id<MTLCommandBuffer> c = opt.unretained ? [queue commandBufferWithUnretainedReferences] : [queue commandBuffer];
  require(c != nil, @"command buffer failed");
  c.label = label;
  return c;
}
static id<MTLCounterSet> timestampSet() {
  for (id<MTLCounterSet> s in dev.counterSets)
    if ([s.name isEqualToString:MTLCommonCounterSetTimestamp]) return s;
  return nil;
}
static TimingMode pickTiming(NSString **why) {
  bool st = [dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];
  bool dr = [dev supportsCounterSampling:MTLCounterSamplingPointAtDrawBoundary];
  bool di = [dev supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary];
  bool bl = [dev supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary];
  bool ts = timestampSet() != nil;
  const std::string &m = opt.passTiming;
  *why = @"requested";
  if (m == "off") return TM_OFF;
  if (m == "split") return TM_SPLIT;
  if (m == "stage" && ts && st) return TM_STAGE;
  if (m == "encoder" && ts && (dr || di)) return TM_ENCODER;
  if (m == "blit" && ts && bl) return TM_BLIT;
  if (m != "auto" && m != "counters") *why = fmt(@"'%s' not supported here, chose automatically", m.c_str());
  else *why = @"automatic";
  if (ts && st) return TM_STAGE;
  if (ts && dr && di) return TM_ENCODER;
  if (ts && bl) return TM_BLIT;
  if (m == "counters") {
    *why = @"no usable timestamp counters";
    return TM_OFF;
  }
  *why = ts ? @"timestamp counters without a usable sampling point" : @"no timestamp counter set";
  return TM_SPLIT;
}

// ---- codificación de un fotograma ---------------------------------------------------------------------------------
struct PassMap {
  int cb[P_COUNT];
};
struct FrameEnc {
  Scene &S;
  SceneSlot &s;
  TimingMode mode;
  NSMutableArray *cbs = [NSMutableArray array];
  id<MTLCommandBuffer> cur = nil;
  PassMap map;
  FrameEnc(Scene &sc, SceneSlot &sl, TimingMode m) : S(sc), s(sl), mode(m) {
    for (int &x : map.cb) x = -1;
  }
  id<MTLCommandBuffer> cbFor(int k) {
    if (!cur || mode == TM_SPLIT) {
      cur = sceneCB(mode == TM_SPLIT ? fmt(@"MetalTest %s", kPassNames[k]) : @"MetalTest frame");
      [cbs addObject:cur];
    }
    map.cb[k] = int(cbs.count) - 1;
    if (mode == TM_BLIT) boundary(k);
    return cur;
  }
  void boundary(int index) {
    auto b = [cur blitCommandEncoder];
    [b sampleCountersInBuffer:s.sb atSampleIndex:NSUInteger(index) withBarrier:YES];
    [b endEncoding];
  }
  bool sampleIn(int k) const {
    return mode == TM_ENCODER && (kPassKind[k] == 'c' ? S.canDispatch : kPassKind[k] == 'r' ? S.canDraw : S.canBlit);
  }
  id<MTLComputeCommandEncoder> compute(int k) {
    auto c = cbFor(k);
    if (mode == TM_STAGE) {
      auto d = [MTLComputePassDescriptor computePassDescriptor];
      d.dispatchType = MTLDispatchTypeSerial;
      d.sampleBufferAttachments[0].sampleBuffer = s.sb;
      d.sampleBufferAttachments[0].startOfEncoderSampleIndex = NSUInteger(2 * k);
      d.sampleBufferAttachments[0].endOfEncoderSampleIndex = NSUInteger(2 * k + 1);
      return [c computeCommandEncoderWithDescriptor:d];
    }
    auto e = [c computeCommandEncoder];
    if (sampleIn(k)) [e sampleCountersInBuffer:s.sb atSampleIndex:NSUInteger(2 * k) withBarrier:YES];
    return e;
  }
  void end(id<MTLComputeCommandEncoder> e, int k) {
    if (sampleIn(k)) [e sampleCountersInBuffer:s.sb atSampleIndex:NSUInteger(2 * k + 1) withBarrier:YES];
    [e endEncoding];
  }
  id<MTLRenderCommandEncoder> render(MTLRenderPassDescriptor *p, int k) {
    auto c = cbFor(k);
    if (mode == TM_STAGE) {
      auto a = p.sampleBufferAttachments[0];
      a.sampleBuffer = s.sb;
      a.startOfVertexSampleIndex = NSUInteger(2 * k);
      a.endOfVertexSampleIndex = MTLCounterDontSample;
      a.startOfFragmentSampleIndex = MTLCounterDontSample;
      a.endOfFragmentSampleIndex = NSUInteger(2 * k + 1);
    }
    auto e = [c renderCommandEncoderWithDescriptor:p];
    if (sampleIn(k)) [e sampleCountersInBuffer:s.sb atSampleIndex:NSUInteger(2 * k) withBarrier:YES];
    return e;
  }
  void end(id<MTLRenderCommandEncoder> e, int k) {
    if (sampleIn(k)) [e sampleCountersInBuffer:s.sb atSampleIndex:NSUInteger(2 * k + 1) withBarrier:YES];
    [e endEncoding];
  }
  id<MTLBlitCommandEncoder> blit(int k) {
    auto c = cbFor(k);
    if (mode == TM_STAGE) {
      auto d = [MTLBlitPassDescriptor blitPassDescriptor];
      d.sampleBufferAttachments[0].sampleBuffer = s.sb;
      d.sampleBufferAttachments[0].startOfEncoderSampleIndex = NSUInteger(2 * k);
      d.sampleBufferAttachments[0].endOfEncoderSampleIndex = NSUInteger(2 * k + 1);
      return [c blitCommandEncoderWithDescriptor:d];
    }
    auto e = [c blitCommandEncoder];
    if (sampleIn(k)) [e sampleCountersInBuffer:s.sb atSampleIndex:NSUInteger(2 * k) withBarrier:YES];
    return e;
  }
  void end(id<MTLBlitCommandEncoder> e, int k) {
    if (sampleIn(k)) [e sampleCountersInBuffer:s.sb atSampleIndex:NSUInteger(2 * k + 1) withBarrier:YES];
    [e endEncoding];
  }
};

static void sceneEvents(Scene &S) {
  if (!S.win) return;
  NSEvent *event;
  while ((event = [NSApp nextEventMatchingMask:NSEventMaskAny untilDate:[NSDate distantPast] inMode:NSDefaultRunLoopMode dequeue:YES]))
    [NSApp sendEvent:event];
}

// Encola un fotograma. Devuelve false si el usuario cerró la ventana.
static bool sceneFrame(Scene &S, long fi, int run, bool measured, TimingMode mode, bool present, int forceSlot = -1) {
  sceneEvents(S);
  if (S.win && !S.win.visible) return false;
  if (dispatch_semaphore_wait(S.inflight, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(opt.timeoutMs * 1e6))) != 0)
    hang(@"scene frame (a frame in flight never completed)");
  if (S.errors.load()) {
    dispatch_semaphore_signal(S.inflight);
    require(false, S.firstError ?: @"scene frame failed");
  }
  int si = forceSlot >= 0 ? forceSlot : int(fi % long(S.slots.size()));
  SceneSlot &s = S.slots[size_t(si)];
  S.recs.emplace_back();
  FrameRec *rec = &S.recs.back();
  rec->index = fi;
  rec->slot = si;
  rec->run = run;
  rec->measured = measured;
  rec->mode = mode;
  double cpu = cpuTimeMs(nullptr, nullptr);
  if (S.prev && S.prev->run == run) S.prev->cpuMs = cpu - S.prevCpu;
  S.prev = rec;
  S.prevCpu = cpu;
  rec->cpuStart = nowMs();
  rec->thermal = thermal();
  double drawableWait = 0;

  SceneParams u = {(uint32_t)S.w, (uint32_t)S.h, S.steps, S.iterations, float(fi) / 60.f, S.objects, 0, 0};
  FrameEnc F(S, s, mode);
  auto e = F.compute(P_ANIMATE);
  [e setComputePipelineState:S.anim];
  [e setBuffer:s.ob offset:0 atIndex:0];
  [e setBytes:&u length:sizeof u atIndex:1];
  [e dispatchThreads:MTLSizeMake(S.objects, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, S.anim.maxTotalThreadsPerThreadgroup), 1, 1)];
  F.end(e, P_ANIMATE);

  auto p = pass(s.hdr);
  p.colorAttachments[1].texture = s.aux;
  p.colorAttachments[1].loadAction = MTLLoadActionClear;
  p.colorAttachments[1].storeAction = MTLStoreActionStore;
  auto re = F.render(p, P_FRACTAL);
  [re setRenderPipelineState:S.fractal];
  [re setFragmentBytes:&u length:sizeof u atIndex:0];
  [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  F.end(re, P_FRACTAL);

  p = pass(s.hdr);
  p.colorAttachments[0].loadAction = MTLLoadActionLoad;
  p.depthAttachment.texture = s.depth;
  p.depthAttachment.loadAction = MTLLoadActionClear;
  p.depthAttachment.clearDepth = 1;
  p.depthAttachment.storeAction = MTLStoreActionDontCare;
  re = F.render(p, P_GEOMETRY);
  [re setRenderPipelineState:S.geo];
  [re setDepthStencilState:S.ds];
  [re setVertexBuffer:s.ob offset:0 atIndex:0];
  [re setVertexBytes:&u length:sizeof u atIndex:1];
  [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:36 instanceCount:S.objects];
  F.end(re, P_GEOMETRY);

  e = F.compute(P_BLOOM);
  [e setComputePipelineState:S.bloom];
  [e setTexture:s.hdr atIndex:0];
  [e setTexture:s.bright atIndex:1];
  [e dispatchThreads:MTLSizeMake(S.w / 2, S.h / 2, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
  F.end(e, P_BLOOM);

  re = F.render(pass(s.final), P_COMPOSITE);
  [re setRenderPipelineState:S.comp];
  [re setFragmentTexture:s.hdr atIndex:0];
  [re setFragmentTexture:s.bright atIndex:1];
  [re setFragmentTexture:s.aux atIndex:2];
  [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  F.end(re, P_COMPOSITE);

  int lastPass = P_COMPOSITE;
  if (present) {
    double t = nowMs();
    if (opt.guiProgress && !CGSizeEqualToSize(S.layer.drawableSize, CGSizeMake(S.w,S.h))) S.layer.drawableSize = CGSizeMake(S.w,S.h);
    id<CAMetalDrawable> dr = [S.layer nextDrawable];
    drawableWait = nowMs() - t;
    rec->drawableWaitMs = drawableWait;
    require(dr != nil, @"drawable unavailable");
    require(dr.texture.width == S.w && dr.texture.height == S.h, @"drawable size changed");
    auto b = F.blit(P_PRESENT);
    [b copyFromTexture:s.final
             sourceSlice:0
             sourceLevel:0
            sourceOrigin:MTLOriginMake(0, 0, 0)
              sourceSize:MTLSizeMake(S.w, S.h, 1)
               toTexture:dr.texture
        destinationSlice:0
        destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0)];
    F.end(b, P_PRESENT);
    [dr addPresentedHandler:^(id<MTLDrawable> d) {
      rec->presentedAt = d.presentedTime;
    }];
    [F.cur presentDrawable:dr];
    lastPass = P_PRESENT;
  }
  if (mode == TM_BLIT) F.boundary(lastPass + 1);
  rec->encodeMs = nowMs() - rec->cpuStart - drawableWait;

  NSArray *cbs = [F.cbs copy];
  PassMap map = F.map;
  id<MTLCounterSampleBuffer> sb = s.sb;
  bool sampled[P_COUNT];
  for (int k = 0; k < P_COUNT; k++) sampled[k] = mode == TM_STAGE || mode == TM_BLIT || F.sampleIn(k);
  struct Flags {
    bool v[P_COUNT];
  } flags;
  memcpy(flags.v, sampled, sizeof sampled);
  Scene *SP = &S;
  [(id<MTLCommandBuffer>)cbs.lastObject addCompletedHandler:^(id<MTLCommandBuffer> last) {
    rec->completeAt = nowMs();
    id<MTLCommandBuffer> first = cbs.firstObject;
    rec->gpuStart = first.GPUStartTime;
    rec->gpuEnd = last.GPUEndTime;
    for (id<MTLCommandBuffer> c in cbs)
      if (c.status != MTLCommandBufferStatusCompleted) {
        @synchronized([NSNull null]) {
          if (!SP->firstError) SP->firstError = cbError(c);
        }
        SP->errors++;
        break;
      }
    if (mode == TM_SPLIT) {
      for (int k = 0; k <= lastPass; k++)
        if (map.cb[k] >= 0) {
          id<MTLCommandBuffer> c = cbs[(NSUInteger)map.cb[k]];
          if (c.GPUEndTime > c.GPUStartTime && c.GPUStartTime > 0) rec->pass[k] = (c.GPUEndTime - c.GPUStartTime) * 1000.0;
        }
    } else if (mode != TM_OFF && sb) {
      NSUInteger n = mode == TM_BLIT ? NSUInteger(lastPass + 2) : NSUInteger(2 * (lastPass + 1));
      NSData *d = [sb resolveCounterRange:NSMakeRange(0, n)];
      if (d.length >= n * sizeof(MTLCounterResultTimestamp)) {
        auto ts = (const MTLCounterResultTimestamp *)d.bytes;
        auto ok = [](uint64_t v) { return v != MTLCounterErrorValue && v != 0; };
        for (int k = 0; k <= lastPass; k++) {
          if (!flags.v[k]) continue;
          uint64_t a = mode == TM_BLIT ? ts[k].timestamp : ts[2 * k].timestamp, b = mode == TM_BLIT ? ts[k + 1].timestamp : ts[2 * k + 1].timestamp;
          if (ok(a) && ok(b) && b >= a) rec->pass[k] = double(b - a);
        }
      }
    }
    if (opt.guiProgress && measured && last.status == MTLCommandBufferStatusCompleted) {
      if (rec->gpuStart > 0 && rec->gpuEnd > rec->gpuStart)
        SP->liveGpuMs.store((rec->gpuEnd - rec->gpuStart) * 1000, std::memory_order_relaxed);
      SP->liveCompleted.fetch_add(1, std::memory_order_release);
    }
    dispatch_semaphore_signal(SP->inflight);
  }];
  for (id<MTLCommandBuffer> c in cbs) [c commit];
  rec->commitAt = nowMs();
  return true;
}
static void sceneDrain(Scene &S) {
  for (int i = 0; i < S.inflightCount; i++)
    if (dispatch_semaphore_wait(S.inflight, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(opt.timeoutMs * 1e6))) != 0)
      hang(@"scene drain (a frame in flight never completed)");
  for (int i = 0; i < S.inflightCount; i++) dispatch_semaphore_signal(S.inflight);
  if (S.errors.load()) require(false, S.firstError ?: @"scene frame failed");
}

// GPU ticks -> ns, con dos muestras de sampleTimestamps al principio y al final de la ejecución
struct Correl {
  MTLTimestamp cpu = 0, gpu = 0;
};
static Correl correlate() {
  Correl c;
  [dev sampleTimestamps:&c.cpu gpuTimestamp:&c.gpu];
  return c;
}
static double nsPerTick(Correl a, Correl b, NSString **how) {
  mach_timebase_info_data_t tb;
  mach_timebase_info(&tb);
  if (b.gpu > a.gpu && b.cpu > a.cpu) {
    double ns = double(b.cpu - a.cpu) * tb.numer / tb.denom;
    *how = @"sampleTimestamps correlation";
    return ns / double(b.gpu - a.gpu);
  }
  *how = @"assumed 1 ns per tick (sampleTimestamps gave nothing)";
  return 1.0;
}

// ---- una ejecución ------------------------------------------------------------------------------------------------
struct RunOut {
  double fps = NAN, frameP50 = NAN, frameP99 = NAN, low1 = NAN, low01 = NAN, gpuP50 = NAN;
  long frames = 0;
  NSMutableDictionary *dict = [NSMutableDictionary dictionary];
  double passP50[P_COUNT];
};
static RunOut sceneRun(Scene &S, int run, TimingMode mode, double seconds, long frames, double warmup) {
  RunOut out;
  for (auto &x : out.passP50) x = NAN;
  bool present = S.layer != nil;
  Counters c0 = readCounters();
  int th0 = thermal();
  Correl k0 = correlate();
  long fi = 0;
  double t0 = nowMs();
  bool open = true;
  S.liveCompleted.store(0);
  S.liveGpuMs.store(NAN);
  if (opt.guiProgress) {
    printf("MT_UI_PHASE\t%s\t%d\n", mode == TM_OFF ? "warmup" : "pass_timing", run);
    if (S.hud) S.hud.stringValue = @"Preparando / calentando GPU…";
  }
  while (open && nowMs() - t0 < warmup * 1000)
    @autoreleasepool {
      open = sceneFrame(S, fi++, run, false, mode, present);
    }
  double ts = nowMs();
  long count = 0, lastDone = 0;
  double lastTick = ts;
  if (opt.guiProgress) printf("MT_UI_PHASE\t%s\t%d\n", mode == TM_OFF ? "measurement" : "pass_timing", run);
  while (open && (frames > 0 ? count < frames : nowMs() - ts < seconds * 1000))
    @autoreleasepool {
      open = sceneFrame(S, fi++, run, true, mode, present);
      if (open) count++;
      if (opt.guiProgress && nowMs() - lastTick >= 350.0) {
        double tick = nowMs(), elapsed = (tick-ts)/1000.0;
        long done = S.liveCompleted.load(std::memory_order_acquire);
        double fps = (done-lastDone)*1000.0/(tick-lastTick), gpu = S.liveGpuMs.load();
        double progress = frames > 0 ? double(done)/double(frames) : elapsed/seconds;
        printf("MT_UI_FRAME\t%d\t%s\t%.3f\t%ld\t%.3f\t%.3f\t%.3f\n", run, mode == TM_OFF ? "measurement" : "pass_timing", elapsed, done, fps, gpu, std::min(1.0,progress));
        if (S.hud) S.hud.stringValue = fmt(@"%.1f FPS  |  GPU %@  |  %lux%lu  |  %ld frames  |  %.1f s", fps, std::isfinite(gpu) ? fmt(@"%.2f ms",gpu) : @"—", (unsigned long)S.w,(unsigned long)S.h,done,elapsed);
        lastTick = tick; lastDone = done;
      }
      if (count && count % 120 == 0) {
        double el = (nowMs() - ts) / 1000;
        printf("run %d frame %ld | %.1f FPS\n", run, count, count / el);
        fflush(stdout);
        if (S.win) S.win.title = fmt(@"MetalTest %s - %.1f FPS - %lux%lu", MT_VERSION, count / el, (unsigned long)S.w, (unsigned long)S.h);
      }
    }
  sceneDrain(S);
  if (opt.guiProgress) require(open, @"Scene window closed before benchmark finished (interrupted)");
  double elapsed = (nowMs() - ts) / 1000;
  Correl k1 = correlate();
  NSString *how = nil;
  double npt = nsPerTick(k0, k1, &how);
  NSString *fatal = nil;
  NSDictionary *cd = counterDelta(c0, readCounters(), &fatal);
  require(!fatal, fmt(@"GPU fault during scene run %d: %@", run, fatal));
  require(count > 1, @"fewer than two frames completed");

  std::vector<const FrameRec *> fr;
  for (auto &r : S.recs)
    if (r.run == run && r.measured) fr.push_back(&r);
  std::vector<double> interval, gpu, latency, encode, cpu, dwait, presentIv, passes[P_COUNT];
  long dropped = 0;
  int thMax = th0;
  double lastPresented = NAN, firstPresented = NAN;
  long presentedN = 0;
  for (size_t i = 0; i < fr.size(); i++) {
    const FrameRec &r = *fr[i];
    if (i) interval.push_back(r.completeAt - fr[i - 1]->completeAt);
    if (r.gpuEnd > r.gpuStart && r.gpuStart > 0) gpu.push_back((r.gpuEnd - r.gpuStart) * 1000);
    latency.push_back(r.completeAt - r.cpuStart);
    encode.push_back(r.encodeMs);
    if (std::isfinite(r.cpuMs)) cpu.push_back(r.cpuMs);
    if (std::isfinite(r.drawableWaitMs)) dwait.push_back(r.drawableWaitMs);
    if (present) {
      if (!(r.presentedAt > 0)) dropped++;
      else {
        if (std::isfinite(lastPresented)) presentIv.push_back((r.presentedAt - lastPresented) * 1000);
        else firstPresented = r.presentedAt;
        lastPresented = r.presentedAt;
        presentedN++;
      }
    }
    thMax = std::max(thMax, r.thermal);
    for (int k = 0; k < P_COUNT; k++)
      if (std::isfinite(r.pass[k])) passes[k].push_back(mode == TM_SPLIT ? r.pass[k] : r.pass[k] * npt / 1e6);
  }
  double span = (fr.back()->completeAt - fr.front()->completeAt) / 1000;
  out.frames = count;
  out.fps = span > 0 ? double(fr.size() - 1) / span : NAN;
  mt::Summary si = mt::summarize(interval, statSeed()), sg = mt::summarize(gpu, statSeed());
  out.frameP50 = si.p50;
  out.frameP99 = si.p99;
  out.low1 = 1000 / si.low1_mean;
  out.low01 = 1000 / si.low01_mean;
  out.gpuP50 = sg.p50;
  NSMutableDictionary *d = out.dict;
  d[@"run"] = @(run);
  d[@"pass_timing"] = @(kTimingNames[mode]);
  d[@"frames"] = @(count);
  d[@"elapsed_s"] = @(elapsed);
  d[@"warmup_s"] = @(warmup);
  d[@"fps"] = num(out.fps);
  d[@"fps_submit_loop"] = num(count / elapsed);
  d[@"one_percent_low_fps"] = num(out.low1);
  d[@"point_one_percent_low_fps"] = num(out.low01);
  d[@"frame_interval_ms"] = summaryDict(si);
  d[@"gpu_ms"] = summaryDict(sg);
  d[@"latency_cpu_start_to_gpu_done_ms"] = summ(latency);
  d[@"cpu_encode_ms"] = summ(encode);
  d[@"process_cpu_ms_per_frame"] = summ(cpu);
  if (present) {
    d[@"drawable_wait_ms"] = summ(dwait);
    d[@"present_interval_ms"] = summ(presentIv);
    d[@"frames_not_presented"] = @(dropped);
    // three rates, never mixed: completed = GPU finished the frame, presented = the compositor showed it
    // (presentedTime), dropped = completed but never shown
    double pspan = presentedN > 1 ? lastPresented - firstPresented : 0;
    d[@"fps_completed"] = num(out.fps);
    d[@"fps_presented"] = num(pspan > 0 ? double(presentedN - 1) / pspan : NAN);
    d[@"frames_presented"] = @(presentedN);
    d[@"frames_dropped_pct"] = num(count > 0 ? 100.0 * dropped / count : NAN);
  }
  if (mode != TM_OFF) {
    NSMutableDictionary *pd = [NSMutableDictionary dictionary];
    double sum = 0;
    for (int k = 0; k < P_COUNT; k++) {
      if (passes[k].empty()) continue;
      mt::Summary sp = mt::summarize(passes[k], statSeed());
      pd[@(kPassNames[k])] = summaryDict(sp);
      out.passP50[k] = sp.p50;
      sum += sp.p50;
    }
    d[@"passes_ms"] = pd;
    d[@"passes_p50_sum_ms"] = num(sum);
    d[@"gpu_ticks"] = how;
    d[@"ns_per_gpu_tick"] = num(npt);
  }
  d[@"thermal"] = @{@"start" : @(th0), @"max" : @(thMax), @"end" : @(thermal())};
  d[@"counters_delta"] = cd;
  return out;
}

#include "scene_ref.mm"

// ---- capturas y referencia ---------------------------------------------------------------------------------------
static std::vector<uint8_t> sceneImage(Scene &S, long frame) {
  sceneDrain(S);
  sceneFrame(S, frame, -1, false, TM_OFF, false, 0);
  sceneDrain(S);
  auto c = cmd(@"snapshot");
  auto b = readback(c, S.slots[0].final);
  done(c);
  std::vector<uint8_t> img(S.w * S.h * 4);
  NSUInteger row = rowBytes(S.w, 4);
  for (NSUInteger y = 0; y < S.h; y++)
    for (NSUInteger x = 0; x < S.w; x++) {
      auto s = (const uint8_t *)b.contents + y * row + x * 4;
      auto d = img.data() + (y * S.w + x) * 4;
      d[0] = s[2];
      d[1] = s[1];
      d[2] = s[0];
      d[3] = s[3];
    }
  return img;
}
static bool writePNG(const std::vector<uint8_t> &rgba, NSUInteger w, NSUInteger h, NSString *path) {
  auto image = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:NULL
                                                       pixelsWide:(NSInteger)w
                                                       pixelsHigh:(NSInteger)h
                                                    bitsPerSample:8
                                                  samplesPerPixel:4
                                                         hasAlpha:YES
                                                         isPlanar:NO
                                                   colorSpaceName:NSDeviceRGBColorSpace
                                                      bytesPerRow:(NSInteger)(w * 4)
                                                     bitsPerPixel:32];
  if (!image.bitmapData) return false;
  memcpy(image.bitmapData, rgba.data(), rgba.size());
  NSData *data = [image representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
  return [data writeToFile:path atomically:YES];
}
static NSString *fnv(const std::vector<uint8_t> &v) {
  uint64_t h = 14695981039346656037ull;
  for (uint8_t b : v) {
    h ^= b;
    h *= 1099511628211ull;
  }
  return fmt(@"%016llx", (unsigned long long)h);
}
// a against b (RGBA8, same size): PSNR, pixels off by more than tol in any channel, the largest channel difference
struct ImgCmp {
  double psnr = INFINITY, badPct = 0;
  int maxDiff = 0;
  bool identical = true;
};
static ImgCmp compareRGBA(const uint8_t *a, const uint8_t *b, size_t px, int tol, std::vector<uint8_t> *diffImg) {
  ImgCmp r;
  double se = 0;
  size_t badPx = 0;
  if (diffImg) diffImg->assign(px * 4, 0);
  for (size_t i = 0; i < px; i++) {
    int m = 0;
    for (int j = 0; j < 3; j++) {
      int dd = abs(int(a[i * 4 + j]) - int(b[i * 4 + j]));
      se += double(dd) * dd;
      m = std::max(m, dd);
      if (diffImg) (*diffImg)[i * 4 + j] = uint8_t(std::min(255, dd * 8));
    }
    if (diffImg) (*diffImg)[i * 4 + 3] = 255;
    r.maxDiff = std::max(r.maxDiff, m);
    badPx += m > tol;
  }
  double mse = se / double(px * 3);
  r.psnr = mse > 0 ? 10 * log10(255.0 * 255.0 / mse) : INFINITY;
  r.badPct = 100.0 * double(badPx) / double(px);
  r.identical = se == 0;
  return r;
}
static NSMutableArray *sceneSnapshots(Scene &S, NSString **cpuFail) {
  NSMutableArray *cpuBad = [NSMutableArray array];
  NSMutableArray *snaps = [NSMutableArray array];
  for (long f : opt.snapFrames) {
    auto a = sceneImage(S, f), b = sceneImage(S, f);
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); i += 4) diff += memcmp(&a[i], &b[i], 4) != 0;
    uint8_t lo = 255, hi = 0;
    size_t opaque = 0;
    for (size_t i = 0; i < a.size(); i += 4) {
      opaque += a[i + 3] == 255;
      for (int j = 0; j < 3; j++) {
        lo = std::min(lo, a[i + j]);
        hi = std::max(hi, a[i + j]);
      }
    }
    NSString *raw = fmt(@"%@.frame%ld.%lux%lu.rgba", outBase, f, (unsigned long)S.w, (unsigned long)S.h);
    NSString *png = fmt(@"%@.frame%ld.png", outBase, f);
    [[NSData dataWithBytes:a.data() length:a.size()] writeToFile:raw atomically:YES];
    bool pngOk = writePNG(a, S.w, S.h, png);
    if (f == opt.snapFrames.front()) writePNG(a, S.w, S.h, [outBase stringByAppendingString:@".png"]);  // nombre de la 0.1
    id cpuRef = @"off (--no-cpu-reference)";
    if (opt.cpuReference) {
      double ms = 0;
      auto ref = sceneReferenceImage(S.w, S.h, S.steps, S.iterations, S.objects, f, &ms);
      std::vector<uint8_t> diff;
      ImgCmp c = compareRGBA(a.data(), ref.data(), size_t(S.w * S.h), opt.refTolerance, &diff);
      NSString *refPng = fmt(@"%@.frame%ld.cpuref.png", outBase, f), *diffPng = fmt(@"%@.frame%ld.cpuref.diff.png", outBase, f);
      writePNG(ref, S.w, S.h, refPng);
      writePNG(diff, S.w, S.h, diffPng);
      bool pass = c.psnr >= opt.cpuRefPsnr && c.badPct <= opt.cpuRefBadPct;
      if (!pass) [cpuBad addObject:fmt(@"frame %ld PSNR %.1f dB, %.2f%% pixels off by more than %d", f, c.psnr, c.badPct, opt.refTolerance)];
      cpuRef = @{
        @"status" : pass ? @"PASS" : @"FAIL",
        @"psnr_db" : std::isfinite(c.psnr) ? (id)@(c.psnr) : (id)@"inf",
        @"bad_pixel_percent" : @(c.badPct),
        @"max_channel_diff" : @(c.maxDiff),
        @"identical" : @(c.identical),
        @"thresholds" : @{@"min_psnr_db" : @(opt.cpuRefPsnr), @"max_bad_pixel_percent" : @(opt.cpuRefBadPct), @"channel_tolerance" : @(opt.refTolerance)},
        @"reference_png" : refPng,
        @"diff_png_x8" : diffPng,
        @"cpu_ms" : @(ms),
        @"oracle" : @"C++ port of scene.metal in double precision, half/unorm8 rounding at every stored target, Metal rasterisation rules"
      };
    }
    [snaps addObject:@{
      @"cpu_reference" : cpuRef,
      @"frame" : @(f),
      @"width" : @(S.w),
      @"height" : @(S.h),
      @"raw_rgba" : raw,
      @"png" : pngOk ? png : (id)[NSNull null],
      @"fnv1a64_rgba" : fnv(a),
      @"deterministic" : @(diff == 0),
      @"pixels_differing_on_rerender" : @(diff),
      @"channel_min" : @(lo),
      @"channel_max" : @(hi),
      @"opaque_pixels" : @(opaque)
    }];
    require(hi - lo > 20 && opaque == S.w * S.h, fmt(@"frame %ld: image is flat or alpha invalid", f));
  }
  *cpuFail = cpuBad.count ? [cpuBad componentsJoinedByString:@"; "] : nil;
  return snaps;
}
// --check-cpu-reference REPORT.json: CPU only, no Metal device. Compares the raw snapshots a scene run already saved
// against the CPU oracle, so the oracle itself can be checked against frames from any driver. Exit 0 if every
// snapshot passes, 1 if one fails, 2 if the report cannot be used.
static int sceneCpuReferenceCheck(NSString *reportPath) {
  NSData *jd = [NSData dataWithContentsOfFile:reportPath];
  NSDictionary *rep = jd ? [NSJSONSerialization JSONObjectWithData:jd options:0 error:nil] : nil;
  NSDictionary *sc = [rep isKindOfClass:[NSDictionary class]] ? rep[@"scene"] : nil;
  NSArray *snaps = [sc isKindOfClass:[NSDictionary class]] ? sc[@"snapshots"] : nil;
  if (![snaps isKindOfClass:[NSArray class]] || !snaps.count) {
    fprintf(stderr, "--check-cpu-reference: %s has no scene.snapshots\n", reportPath.UTF8String);
    return 2;
  }
  uint32_t steps = [sc[@"ray_steps"] unsignedIntValue], iters = [sc[@"fractal_iterations"] unsignedIntValue],
           objects = [sc[@"instances"] unsignedIntValue];
  NSString *dir = [reportPath stringByDeletingLastPathComponent];
  int rc = 0;
  for (NSDictionary *s in snaps) {
    NSUInteger W = [s[@"width"] unsignedIntegerValue], H = [s[@"height"] unsignedIntegerValue];
    long f = [s[@"frame"] longValue];
    NSString *raw = s[@"raw_rgba"];
    NSData *img = [raw isKindOfClass:[NSString class]] ? [NSData dataWithContentsOfFile:raw] : nil;
    if (!img && [raw isKindOfClass:[NSString class]]) img = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:raw.lastPathComponent]];
    if (!img || img.length != W * H * 4) {
      fprintf(stderr, "frame %ld: raw snapshot missing or wrong size\n", f);
      return 2;
    }
    double ms = 0;
    auto ref = sceneReferenceImage(W, H, steps, iters, objects, f, &ms);
    std::vector<uint8_t> diff;
    ImgCmp c = compareRGBA((const uint8_t *)img.bytes, ref.data(), W * H, opt.refTolerance, &diff);
    NSString *base = [dir stringByAppendingPathComponent:fmt(@"cpucheck.frame%ld", f)];
    writePNG(ref, W, H, [base stringByAppendingString:@".cpuref.png"]);
    writePNG(diff, W, H, [base stringByAppendingString:@".diff.png"]);
    bool pass = c.psnr >= opt.cpuRefPsnr && c.badPct <= opt.cpuRefBadPct;
    if (!pass) rc = 1;
    printf("frame %ld %lux%lu steps %u iters %u objects %u: %s PSNR %.2f dB, %.4f%% px off by >%d, max diff %d, cpu %.0f ms\n", f,
           (unsigned long)W, (unsigned long)H, steps, iters, objects, pass ? "PASS" : "FAIL", c.psnr, c.badPct, opt.refTolerance, c.maxDiff, ms);
  }
  return rc;
}
static NSDictionary *sceneReference(NSArray *snaps, NSString **failure) {
  NSData *jd = [NSData dataWithContentsOfFile:opt.reference];
  require(jd != nil, fmt(@"--reference: cannot read %@", opt.reference));
  NSDictionary *ref = [NSJSONSerialization JSONObjectWithData:jd options:0 error:nil];
  NSArray *rs = ref[@"scene"][@"snapshots"];
  require([rs isKindOfClass:[NSArray class]], @"--reference: the report has no scene.snapshots (made with MetalTest, or with MetalAbyss 0.2 or later as it was called before?)");
  NSString *refDir = [opt.reference stringByDeletingLastPathComponent];
  NSMutableArray *cmp = [NSMutableArray array];
  NSMutableArray *bad = [NSMutableArray array];
  for (NSDictionary *s in snaps) {
    NSDictionary *match = nil;
    for (NSDictionary *r in rs)
      if ([r[@"frame"] isEqual:s[@"frame"]] && [r[@"width"] isEqual:s[@"width"]] && [r[@"height"] isEqual:s[@"height"]]) match = r;
    if (!match) {
      [cmp addObject:@{@"frame" : s[@"frame"], @"status" : @"no reference snapshot with this frame and size"}];
      continue;
    }
    NSString *rp = match[@"raw_rgba"];
    if (![[NSFileManager defaultManager] fileExistsAtPath:rp]) rp = [refDir stringByAppendingPathComponent:rp.lastPathComponent];
    NSData *rd = [NSData dataWithContentsOfFile:rp], *md = [NSData dataWithContentsOfFile:s[@"raw_rgba"]];
    if (!rd || rd.length != md.length) {
      [cmp addObject:@{@"frame" : s[@"frame"], @"status" : fmt(@"reference raw image missing or wrong size: %@", rp)}];
      [bad addObject:fmt(@"frame %@ reference unreadable", s[@"frame"])];
      continue;
    }
    auto a = (const uint8_t *)md.bytes, b = (const uint8_t *)rd.bytes;
    size_t px = md.length / 4, badPx = 0;
    double se = 0;
    int maxDiff = 0;
    std::vector<uint8_t> diffImg(md.length);
    for (size_t i = 0; i < px; i++) {
      int m = 0;
      for (int j = 0; j < 3; j++) {
        int dd = abs(int(a[i * 4 + j]) - int(b[i * 4 + j]));
        se += double(dd) * dd;
        m = std::max(m, dd);
        diffImg[i * 4 + j] = uint8_t(std::min(255, dd * 8));
      }
      diffImg[i * 4 + 3] = 255;
      maxDiff = std::max(maxDiff, m);
      badPx += m > opt.refTolerance;
    }
    double mse = se / double(px * 3), psnr = mse > 0 ? 10 * log10(255.0 * 255.0 / mse) : INFINITY;
    double badPct = 100.0 * double(badPx) / double(px);
    NSString *diffPng = fmt(@"%@.frame%@.diff.png", outBase, s[@"frame"]);
    writePNG(diffImg, [s[@"width"] unsignedIntegerValue], [s[@"height"] unsignedIntegerValue], diffPng);
    bool pass = psnr >= opt.refPsnr && badPct <= opt.refBadPct;
    if (!pass) [bad addObject:fmt(@"frame %@ PSNR %.1f dB, %.2f%% pixels off by more than %d", s[@"frame"], psnr, badPct, opt.refTolerance)];
    [cmp addObject:@{
      @"frame" : s[@"frame"],
      @"status" : pass ? @"PASS" : @"FAIL",
      @"psnr_db" : std::isfinite(psnr) ? (id)@(psnr) : (id)@"inf",
      @"bad_pixel_percent" : @(badPct),
      @"max_channel_diff" : @(maxDiff),
      @"identical" : @(se == 0),
      @"diff_png_x8" : diffPng,
      @"reference_raw" : rp
    }];
  }
  *failure = bad.count ? [bad componentsJoinedByString:@"; "] : nil;
  return @{
    @"reference_report" : opt.reference,
    @"reference_gpu" : ref[@"gpu"] ?: @"?",
    @"reference_driver" : ref[@"driver"][@"plugin_version"] ?: [NSNull null],
    @"thresholds" : @{@"min_psnr_db" : @(opt.refPsnr), @"max_bad_pixel_percent" : @(opt.refBadPct), @"channel_tolerance" : @(opt.refTolerance)},
    @"frames" : cmp
  };
}

// ---- la prueba ---------------------------------------------------------------------------------------------------
static NSString *sceneBenchmark() {
  Scene S;
  S.w = opt.w;
  S.h = opt.h;
  S.steps = opt.steps;
  S.iterations = opt.iterations;
  S.objects = opt.objects;
  S.inflightCount = std::max(1, std::min(4, opt.inflight));
  S.inflight = dispatch_semaphore_create(S.inflightCount);
  S.canDraw = [dev supportsCounterSampling:MTLCounterSamplingPointAtDrawBoundary];
  S.canDispatch = [dev supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary];
  S.canBlit = [dev supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary];
  NSString *why = nil;
  TimingMode tmode = pickTiming(&why);

  auto l = lib(@"scene");
  auto full = fn(l, @"fullscreen");
  auto d = [MTLRenderPipelineDescriptor new];
  d.vertexFunction = full;
  d.fragmentFunction = fn(l, @"sceneFragment");
  d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
  d.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
  S.fractal = rps(d);
  auto gd = [MTLRenderPipelineDescriptor new];
  gd.vertexFunction = fn(l, @"geometry");
  gd.fragmentFunction = fn(l, @"geometryFrag");
  gd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
  gd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
  S.geo = rps(gd);
  auto dd = [MTLDepthStencilDescriptor new];
  dd.depthCompareFunction = MTLCompareFunctionLess;
  dd.depthWriteEnabled = YES;
  S.ds = [dev newDepthStencilStateWithDescriptor:dd];
  require(S.ds != nil, @"scene depth state failed");
  auto cd = [MTLRenderPipelineDescriptor new];
  cd.vertexFunction = full;
  cd.fragmentFunction = fn(l, @"composite");
  cd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
  S.comp = rps(cd);
  S.anim = cps(fn(l, @"animate"));
  S.bloom = cps(fn(l, @"bloom"));
  id<MTLCounterSet> tset = timestampSet();
  for (int i = 0; i < S.inflightCount; i++) {
    SceneSlot s;
    s.ob = buf(S.objects * 32, MTLResourceStorageModePrivate);
    s.hdr = tex(MTLPixelFormatRGBA16Float, S.w, S.h, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    s.aux = tex(MTLPixelFormatRGBA16Float, S.w, S.h, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    s.bright = tex(MTLPixelFormatRGBA16Float, S.w / 2, S.h / 2, MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead);
    s.depth = tex(MTLPixelFormatDepth32Float, S.w, S.h, MTLTextureUsageRenderTarget);
    s.final = tex(MTLPixelFormatBGRA8Unorm, S.w, S.h, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    if (tset && tmode != TM_OFF && tmode != TM_SPLIT) {
      auto sd = [MTLCounterSampleBufferDescriptor new];
      sd.counterSet = tset;
      sd.storageMode = MTLStorageModeShared;
      sd.sampleCount = 16;
      sd.label = @"pass timestamps";
      NSError *e = nil;
      s.sb = [dev newCounterSampleBufferWithDescriptor:sd error:&e];
      if (!s.sb) {
        why = fmt(@"counter sample buffer refused (%@): split command buffers", err(e));
        tmode = TM_SPLIT;
      }
    }
    S.slots.push_back(s);
  }
  if (opt.window) {
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    [NSApp finishLaunching];
    CGFloat vw = std::min<CGFloat>(1280, S.w), vh = vw * S.h / S.w;
    if (vh > 720) { vh = 720; vw = vh * S.w / S.h; }
    NSRect rect = NSMakeRect(0, 0, vw, vh + (opt.guiProgress ? 42 : 0));
    S.win = [[NSWindow alloc] initWithContentRect:rect
                                        styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | (opt.guiProgress ? NSWindowStyleMaskResizable : 0)
                                          backing:NSBackingStoreBuffered
                                            defer:NO];
    S.win.releasedWhenClosed = NO;
    S.layer = [CAMetalLayer layer];
    S.layer.device = dev;
    S.layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    S.layer.framebufferOnly = NO;
    S.layer.drawableSize = CGSizeMake(S.w, S.h);
    S.layer.displaySyncEnabled = opt.vsync;
    S.layer.maximumDrawableCount = (NSUInteger)std::max(2, std::min(3, opt.drawables));
    if (opt.guiProgress) {
      MAViewport *view = [[MAViewport alloc] initWithFrame:rect];
      view.wantsLayer = YES;
      view.layer.backgroundColor = NSColor.blackColor.CGColor;
      view.renderAspect = CGFloat(S.w)/CGFloat(S.h);
      view.canvas = [[NSView alloc] initWithFrame:NSZeroRect];
      view.canvas.wantsLayer = YES;
      view.canvas.layer = S.layer;
      view.hud = [NSTextField labelWithString:@"METALTEST  •  GPU benchmark"];
      view.hud.textColor = [NSColor colorWithRed:0.70 green:0.95 blue:0.31 alpha:1];
      view.hud.font = [NSFont monospacedDigitSystemFontOfSize:13 weight:NSFontWeightMedium];
      [view addSubview:view.canvas]; [view addSubview:view.hud];
      S.hud = view.hud;
      S.win.contentView = view;
      S.win.minSize = NSMakeSize(500, 320);
      S.win.collectionBehavior = NSWindowCollectionBehaviorFullScreenPrimary;
      [view setNeedsLayout:YES]; [view layoutSubtreeIfNeeded];
      S.layer.drawableSize = CGSizeMake(S.w,S.h);
    } else {
      S.win.contentView.wantsLayer = YES;
      S.win.contentView.layer = S.layer;
    }
    [S.win center];
    [S.win makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
  }

  // ejecuciones de FPS: sin marcas de tiempo
  std::vector<RunOut> runs;
  NSMutableArray *runDicts = [NSMutableArray array];
  for (int r = 0; r < std::max(1, opt.repeat); r++) {
    runs.push_back(sceneRun(S, r, TM_OFF, opt.seconds, opt.frames, r == 0 ? opt.warmup : std::min(opt.warmup, 1.0)));
    [runDicts addObject:runs.back().dict];
    printf("RUN %d: %.2f FPS, frame p50 %.3f ms, p99 %.3f ms, 1%% low %.1f FPS, GPU p50 %.3f ms\n", r, runs.back().fps, runs.back().frameP50,
           runs.back().frameP99, runs.back().low1, runs.back().gpuP50);
    if (NSNumber *pf = runs.back().dict[@"fps_presented"]; [pf isKindOfClass:[NSNumber class]])
      printf("RUN %d present: completed %.2f FPS, presented %.2f FPS, %ld presented, %.2f%% dropped\n", r, runs.back().fps,
             pf.doubleValue, [runs.back().dict[@"frames_presented"] longValue], [runs.back().dict[@"frames_dropped_pct"] doubleValue]);
    fflush(stdout);
    if (S.win && !S.win.visible) break;
  }
  // tiempos por pase: ejecución aparte
  RunOut timing;
  for (auto &x : timing.passP50) x = NAN;
  bool haveTiming = false;
  if (tmode != TM_OFF && !(S.win && !S.win.visible)) {
    long tf = opt.frames > 0 ? std::min<long>(opt.frames, 600) : 0;
    timing = sceneRun(S, 1000, tmode, std::min(opt.seconds, 3.0), tf, 0.5);
    haveTiming = true;
  }
  if (opt.guiProgress) printf("MT_UI_PHASE\tsnapshots\t0\n");
  NSString *cpuFail = nil;
  NSMutableArray *snaps = sceneSnapshots(S, &cpuFail);
  NSString *refFail = nil;
  NSDictionary *refDict = opt.reference ? sceneReference(snaps, &refFail) : nil;

  // entre ejecuciones
  std::vector<double> fps;
  for (auto &r : runs) fps.push_back(r.fps);
  double mean = 0;
  for (double f : fps) mean += f;
  mean /= double(fps.size());
  double sd = 0;
  for (double f : fps) sd += (f - mean) * (f - mean);
  sd = fps.size() > 1 ? sqrt(sd / double(fps.size() - 1)) : NAN;
  double half = fps.size() > 1 ? mt::t95(double(fps.size() - 1)) * sd / sqrt(double(fps.size())) : NAN;

  NSMutableDictionary *scene = [@{
    @"width" : @(S.w),
    @"height" : @(S.h),
    @"preset" : @(opt.preset.c_str()),
    @"ray_steps" : @(S.steps),
    @"fractal_iterations" : @(S.iterations),
    @"instances" : @(S.objects),
    @"triangles_per_frame" : @(S.objects * 12 + 2),
    @"frames_in_flight" : @(S.inflightCount),
    @"window" : @(opt.window),
    @"vsync" : @(opt.window && opt.vsync),
    @"drawables" : opt.window ? (id)@(S.layer.maximumDrawableCount) : (id)[NSNull null],
    @"unretained_references" : @(opt.unretained),
    @"requested_seconds" : @(opt.seconds),
    @"requested_frames" : @(opt.frames),
    @"runs" : runDicts,
    @"across_runs" : @{
      @"fps_per_run" : @[],
      @"fps_mean" : num(mean),
      @"fps_stdev" : num(sd),
      @"fps_cv" : num(sd / mean),
      @"fps_ci95" : @[ num(mean - half), num(mean + half) ],
      @"note" : @"the honest interval: frames inside one run are autocorrelated, runs are not"
    },
    @"pass_timing" : @{@"mode" : @(kTimingNames[tmode]), @"why" : why ?: @"", @"run" : haveTiming ? (id)timing.dict : (id)[NSNull null]},
    @"snapshots" : snaps,
    @"image_validation" : refDict ? (id)refDict : (id)@"none: pass --reference <report.json of a trusted run> to compare pixels",
    @"cpu_reference_validation" : !opt.cpuReference ? @"off (--no-cpu-reference)" : cpuFail ? (id)cpuFail : (id)@"PASS: every snapshot matches the CPU reference"
  } mutableCopy];
  NSMutableArray *fpsArr = [NSMutableArray array];
  for (double f : fps) [fpsArr addObject:num(f)];
  NSMutableDictionary *ar = [scene[@"across_runs"] mutableCopy];
  ar[@"fps_per_run"] = fpsArr;
  scene[@"across_runs"] = ar;
  report[@"scene"] = scene;
  const RunOut &r0 = runs.front();
  report[@"benchmark"] = @{
    @"width" : @(S.w),
    @"height" : @(S.h),
    @"frames" : @(r0.frames),
    @"fps_wall" : num(r0.fps),
    @"median_frame_ms" : num(r0.frameP50),
    @"p99_frame_ms" : num(r0.frameP99),
    @"one_percent_low_fps" : num(r0.low1),
    @"gpu_median_ms" : num(r0.gpuP50),
    @"frames_in_flight" : @(S.inflightCount),
    @"presented" : @(opt.window),
    @"note" : @"run 0 only; see scene.runs and scene.across_runs"
  };

  // con varias ejecuciones, la media de cada una (no solo la primera)
  auto avgOf = [&](double RunOut::*f) {
    double sum = 0;
    for (auto &r : runs) sum += r.*f;
    return sum / double(runs.size());
  };
  const double aP50 = avgOf(&RunOut::frameP50), aP99 = avgOf(&RunOut::frameP99), aLow1 = avgOf(&RunOut::low1), aLow01 = avgOf(&RunOut::low01),
               aGpu = avgOf(&RunOut::gpuP50);
  metric(@"fps", runs.size() > 1 ? mean : r0.fps);
  if (runs.size() > 1) {
    metric(@"fps_ci95_lo", mean - half);
    metric(@"fps_ci95_hi", mean + half);
  }
  metric(@"frame_ms_p50", aP50);
  metric(@"frame_ms_p99", aP99);
  metric(@"one_percent_low_fps", aLow1);
  metric(@"point_one_percent_low_fps", aLow01);
  metric(@"gpu_ms_p50", aGpu);
  NSMutableString *ps = [NSMutableString string];
  if (haveTiming)
    for (int k = 0; k < P_COUNT; k++)
      if (std::isfinite(timing.passP50[k])) {
        metric(fmt(@"pass_%s_ms_p50", kPassNames[k]), timing.passP50[k]);
        [ps appendFormat:@"%@%s %.3f", ps.length ? @", " : @"", kPassNames[k], timing.passP50[k]];
      }
  if (opt.csv) {
    NSMutableString *csv = [NSMutableString stringWithString:@"run,frame,slot,measured,pass_timing,cpu_start_ms,encode_ms,drawable_wait_ms,commit_ms,"
                                                             @"complete_ms,gpu_ms,latency_ms,process_cpu_ms,thermal,presented_s"];
    for (int k = 0; k < P_COUNT; k++) [csv appendFormat:@",%s_raw", kPassNames[k]];
    [csv appendString:@"\n"];
    for (auto &r : S.recs) {
      if (r.run < 0) continue;
      double g = r.gpuEnd > r.gpuStart && r.gpuStart > 0 ? (r.gpuEnd - r.gpuStart) * 1000 : NAN;
      [csv appendFormat:@"%d,%ld,%d,%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%.6f", r.run, r.index, r.slot, r.measured, kTimingNames[r.mode],
                        r.cpuStart, r.encodeMs, r.drawableWaitMs, r.commitAt, r.completeAt, g, r.completeAt - r.cpuStart, r.cpuMs, r.thermal,
                        r.presentedAt];
      for (int k = 0; k < P_COUNT; k++) [csv appendFormat:@",%.1f", r.pass[k]];
      [csv appendString:@"\n"];
    }
    NSString *p = [outBase stringByAppendingString:@".frames.csv"];
    [csv writeToFile:p atomically:YES encoding:NSUTF8StringEncoding error:nil];
    scene[@"frames_csv"] = p;
  }
  flush();
  if (S.win) [S.win close];
  require(!refFail, [@"image differs from the reference: " stringByAppendingString:refFail ?: @""]);
  require(!cpuFail, [@"image differs from the CPU reference: " stringByAppendingString:cpuFail ?: @""]);
  printf("RESULT %.2f FPS (p50 %.3f ms, p99 %.3f ms, 1%% low %.1f FPS)%s\n", runs.size() > 1 ? mean : r0.fps, aP50, aP99, aLow1,
         runs.size() > 1 ? fmt(@", %zu runs CI95 %.2f..%.2f", runs.size(), mean - half, mean + half).UTF8String : "");
  NSString *det = [snaps.firstObject[@"deterministic"] boolValue] ? @"deterministic" : @"NOT deterministic on re-render";
  return fmt(@"%.2f FPS%@, frame p50 %.3f ms / p99 %.3f ms, 1%% low %.1f FPS, GPU p50 %.3f ms, %d in flight; passes (%s, ms p50): %@; image %@%@%@",
             runs.size() > 1 ? mean : r0.fps, runs.size() > 1 ? fmt(@" (mean of %zu, CI95 +-%.2f)", runs.size(), half) : @"", aP50,
             aP99, aLow1, aGpu, S.inflightCount, kTimingNames[tmode], ps.length ? ps : @"none", det,
             refDict ? @", matches the reference" : @"", opt.cpuReference ? @", matches the CPU reference" : @"");
}

static void registerScene() {
  reg("scene", "scene_mrt_hdr_compute_instancing_bloom", [] { return sceneBenchmark(); });
}
