// MetalTest - estado común, ayudas de Metal, tiempos y contadores del driver
#pragma once
#import <AppKit/AppKit.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <QuartzCore/CAMetalLayer.h>
#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <crt_externs.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <objc/runtime.h>
#include <simd/simd.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>
#include "stats.h"
#include "driver_log.h"

#define MT_VERSION "0.3"

using Clock = std::chrono::steady_clock;

// ---- opciones ----------------------------------------------------------------------------------------------------
struct Options {
  std::vector<std::string> only;  // nombres o prefijos con *
  std::set<std::string> suites = {"tests", "micro", "compile", "scene", "extra"};
  int testRepeat = 1;
  double timeoutMs = 10000;
  uint64_t seed = 0;
  bool seedGiven = false;
  bool hashDriver = true;
  bool driverLog = false;
  bool requireAirNir = false;
  bool microQuick = false;
  // escena
  NSUInteger w = 1920, h = 1080;
  double seconds = 20, warmup = 2;
  long frames = 0;
  int inflight = 1, repeat = 1, drawables = 3;
  bool window = false, vsync = false, csv = false, unretained = false;
  bool guiProgress = false;  // structured live events for the desktop launcher
  std::string passTiming = "auto";  // auto|counters|split|off
  std::string preset = "high";
  uint32_t steps = 128, iterations = 10, objects = 2048;
  std::vector<long> snapFrames = {0};
  NSString *reference = nil;
  double refPsnr = 30, refBadPct = 1.0;
  int refTolerance = 8;
  bool cpuReference = true;          // the scene's snapshots against the CPU port of scene.metal
  double cpuRefPsnr = 30, cpuRefBadPct = 1.0;
};
static Options opt;

// ---- estado global -----------------------------------------------------------------------------------------------
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static NSString *root;
static NSMutableArray *results;
static NSMutableDictionary *report;
static NSString *output;   // ruta del JSON
static NSString *outBase;  // ruta sin .json, para los archivos de al lado
static NSMutableDictionary *gLibs;           // metallib cargadas (una vez)
static NSMutableDictionary *gLibInfo;        // tiempos de carga
static NSMutableArray *gPipelines;           // cada pipeline creado: tipo, funciones, ms, prueba
static std::string gCurrentTest = "(inicio)";

// lo que una prueba acumula mientras corre
struct TestCtx {
  double gpuMs = 0, compileMs = 0;
  int commandBuffers = 0;
  NSMutableArray *pipelines = [NSMutableArray array];
  NSMutableDictionary *metrics = [NSMutableDictionary dictionary];
  NSMutableSet *functions = [NSMutableSet set];
};
static TestCtx *gCtx = nullptr;

// ---- utilidades --------------------------------------------------------------------------------------------------
static inline id num(double v) { return std::isfinite(v) ? (id)@(v) : (id)[NSNull null]; }
static inline double nowMs() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
static inline uint64_t nowNs() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static inline void metric(NSString *k, double v) {
  if (gCtx) gCtx->metrics[k] = num(v);
}
static inline void metricObj(NSString *k, id v) {
  if (gCtx && v) gCtx->metrics[k] = v;
}
static NSString *fmt(NSString *f, ...) NS_FORMAT_FUNCTION(1, 2);
static NSString *fmt(NSString *f, ...) {
  va_list a;
  va_start(a, f);
  NSString *s = [[NSString alloc] initWithFormat:f arguments:a];
  va_end(a);
  return s;
}

static void require(bool b, NSString *s) {
  if (!b) @throw [NSException exceptionWithName:@"TestFailure" reason:s userInfo:nil];
}
static void skip(NSString *s) { @throw [NSException exceptionWithName:@"Unsupported" reason:s userInfo:nil]; }
static NSString *err(NSError *e) { return e.localizedDescription ?: @"no diagnostic"; }

static void flush() {
  NSError *e = nil;
  NSData *d = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&e];
  if (d)
    [d writeToFile:output atomically:YES];
  else
    fprintf(stderr, "JSON no escrito: %s\n", err(e).UTF8String);
}

static NSDictionary *summaryDict(const mt::Summary &s) {
  NSMutableArray *hist = [NSMutableArray array];
  const auto &e = mt::hist_edges();
  for (size_t i = 0; i < s.hist.size(); i++)
    [hist addObject:@{@"le_ms" : i < e.size() ? (id)@(e[i]) : (id)@"inf", @"count" : @(s.hist[i])}];
  return @{
    @"n" : @(s.n),
    @"mean" : num(s.mean),
    @"stdev" : num(s.stdev),
    @"cv" : num(s.cv),
    @"min" : num(s.min),
    @"max" : num(s.max),
    @"p50" : num(s.p50),
    @"p90" : num(s.p90),
    @"p95" : num(s.p95),
    @"p99" : num(s.p99),
    @"p999" : num(s.p999),
    @"low1_mean" : num(s.low1_mean),
    @"low01_mean" : num(s.low01_mean),
    @"ci95_median" : @[ num(s.ci95_median_lo), num(s.ci95_median_hi) ],
    @"ci95_mean" : @[ num(s.ci95_mean_lo), num(s.ci95_mean_hi) ],
    @"over_2x_median" : @(s.over2x),
    @"over_3x_median" : @(s.over3x),
    @"histogram" : hist
  };
}

// ---- contadores del driver (sysctl de solo lectura de NVRM.kext / NVRMFB.kext) -----------------------------------
// Un fallo de GPU durante una prueba invalida la prueba aunque los datos salgan bien: el canal se reconstruyó.
static const char *kCounterNames[] = {"debug.nvrm_xid_count",        "debug.nvrm_chan_recovered", "debug.nvrm_chan_gave_up",
                                      "debug.nvrm_chan_dropped",     "debug.nvrm_chan_kicks",     "debug.nvrmfb_vram_power_events",
                                      "debug.nvrm_bugchecks",        "debug.nvrm_rm_asserts"};
static const int kCounterCount = sizeof kCounterNames / sizeof *kCounterNames;
static const bool kCounterFatal[] = {true, true, true, true, false, false, true, false};
struct Counters {
  int64_t v[16] = {};
  bool have[16] = {};
};
static Counters readCounters() {
  Counters c;
  for (int i = 0; i < kCounterCount; i++) {
    int64_t v = 0;
    size_t len = sizeof v;
    if (sysctlbyname(kCounterNames[i], &v, &len, NULL, 0) == 0) {
      if (len == 4) v = (int64_t)(int32_t)v;
      c.v[i] = v;
      c.have[i] = true;
    }
  }
  return c;
}
// diferencias, y si alguna es de fallo
static NSDictionary *counterDelta(const Counters &a, const Counters &b, NSString **fatal) {
  NSMutableDictionary *d = [NSMutableDictionary dictionary];
  NSMutableArray *bad = [NSMutableArray array];
  for (int i = 0; i < kCounterCount; i++) {
    if (!a.have[i] || !b.have[i]) continue;
    int64_t x = b.v[i] - a.v[i];
    NSString *k = [@(kCounterNames[i]) stringByReplacingOccurrencesOfString:@"debug." withString:@""];
    if (x) d[k] = @(x);
    if (x > 0 && kCounterFatal[i]) [bad addObject:fmt(@"%@ +%lld", k, (long long)x)];
  }
  if (fatal) *fatal = bad.count ? [bad componentsJoinedByString:@", "] : nil;
  return d;
}
static NSDictionary *countersDict(const Counters &c) {
  NSMutableDictionary *d = [NSMutableDictionary dictionary];
  for (int i = 0; i < kCounterCount; i++)
    if (c.have[i]) d[[@(kCounterNames[i]) stringByReplacingOccurrencesOfString:@"debug." withString:@""]] = @(c.v[i]);
  return d;
}

static uint64_t physFootprint() {
  task_vm_info_data_t info;
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &n) != KERN_SUCCESS) return 0;
  return info.phys_footprint;
}
static double cpuTimeMs(double *user, double *sys) {
  struct rusage r;
  getrusage(RUSAGE_SELF, &r);
  double u = r.ru_utime.tv_sec * 1000.0 + r.ru_utime.tv_usec / 1000.0, s = r.ru_stime.tv_sec * 1000.0 + r.ru_stime.tv_usec / 1000.0;
  if (user) *user = u;
  if (sys) *sys = s;
  return u + s;
}
static int thermal() { return (int)[NSProcessInfo processInfo].thermalState; }

// ---- cuelgues ----------------------------------------------------------------------------------------------------
static void finishDriverLog();  // driver.mm
[[noreturn]] static void hang(NSString *what) {
  Counters c = readCounters();
  fprintf(stderr, "TIMEOUT en %s: %s no terminó en %.0f ms; se guarda el informe y se sale (el estado de la GPU es desconocido)\n",
          gCurrentTest.c_str(), what.UTF8String, opt.timeoutMs);
  report[@"hang"] = @{@"test" : @(gCurrentTest.c_str()), @"command_buffer" : what ?: @"", @"timeout_ms" : @(opt.timeoutMs),
                      @"counters" : countersDict(c)};
  [results addObject:@{@"test" : @(gCurrentTest.c_str()), @"status" : @"TIMEOUT",
                       @"detail" : fmt(@"%@ did not complete in %.0f ms", what, opt.timeoutMs)}];
  report[@"complete"] = @NO;
  finishDriverLog();
  flush();
  _exit(3);
}

// ---- ayudas de Metal ---------------------------------------------------------------------------------------------
static id<MTLLibrary> lib(NSString *n) {
  if (id<MTLLibrary> l = gLibs[n]) return l;
  NSError *e = nil;
  NSString *p = [root stringByAppendingPathComponent:[n stringByAppendingString:@".metallib"]];
  require([[NSFileManager defaultManager] fileExistsAtPath:p], [@"Missing library: " stringByAppendingString:p]);
  double t = nowMs();
  id<MTLLibrary> l = [dev newLibraryWithURL:[NSURL fileURLWithPath:p] error:&e];
  t = nowMs() - t;
  require(l != nil, fmt(@"library %@: %@", n, err(e)));
  gLibs[n] = l;
  gLibInfo[n] = @{@"load_ms" : @(t), @"functions" : @(l.functionNames.count), @"first_test" : @(gCurrentTest.c_str())};
  if (gCtx) gCtx->compileMs += t;
  return l;
}
static void notePipeline(NSString *kind, NSArray *fns, double ms) {
  NSDictionary *d = @{@"kind" : kind, @"functions" : fns, @"ms" : @(ms), @"test" : @(gCurrentTest.c_str())};
  [gPipelines addObject:d];
  if (gCtx) {
    [gCtx->pipelines addObject:d];
    gCtx->compileMs += ms;
    [gCtx->functions addObjectsFromArray:fns];
  }
}
static id<MTLFunction> fn(id<MTLLibrary> l, NSString *n) {
  double t = nowMs();
  id<MTLFunction> f = [l newFunctionWithName:n];
  t = nowMs() - t;
  require(f != nil, [@"Missing shader: " stringByAppendingString:n]);
  if (gCtx) gCtx->compileMs += t;
  return f;
}
static id<MTLFunction> fnc(id<MTLLibrary> l, NSString *n, MTLFunctionConstantValues *v) {
  NSError *e = nil;
  double t = nowMs();
  id<MTLFunction> f = [l newFunctionWithName:n constantValues:v error:&e];
  t = nowMs() - t;
  require(f != nil, fmt(@"%@: %@", n, err(e)));
  if (gCtx) gCtx->compileMs += t;
  return f;
}
static id<MTLComputePipelineState> cps(id<MTLFunction> f) {
  NSError *e = nil;
  double t = nowMs();
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
  t = nowMs() - t;
  require(p != nil, fmt(@"compute pipeline %@: %@", f.name, err(e)));
  notePipeline(@"compute", @[ f.name ?: @"?" ], t);
  return p;
}
static NSArray *renderFns(MTLRenderPipelineDescriptor *d) {
  NSMutableArray *a = [NSMutableArray array];
  if (d.vertexFunction) [a addObject:d.vertexFunction.name ?: @"?"];
  if (d.fragmentFunction) [a addObject:d.fragmentFunction.name ?: @"?"];
  return a;
}
static id<MTLRenderPipelineState> rps(MTLRenderPipelineDescriptor *d) {
  NSError *e = nil;
  double t = nowMs();
  id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
  t = nowMs() - t;
  require(p != nil, fmt(@"render pipeline %@: %@", [renderFns(d) componentsJoinedByString:@"/"], err(e)));
  notePipeline(@"render", renderFns(d), t);
  return p;
}
static id<MTLBuffer> buf(NSUInteger n, MTLResourceOptions o = MTLResourceStorageModeShared) {
  id<MTLBuffer> b = [dev newBufferWithLength:std::max<NSUInteger>(n, 4) options:o];
  require(b != nil, fmt(@"buffer allocation failed (%lu bytes)", (unsigned long)n));
  return b;
}
static MTLStorageMode hostTexStorage() { return dev.hasUnifiedMemory ? MTLStorageModeShared : MTLStorageModeManaged; }
static id<MTLTexture> tex(MTLPixelFormat f, NSUInteger w, NSUInteger h, MTLTextureUsage u, NSUInteger samples = 1,
                          MTLStorageMode storage = MTLStorageModePrivate) {
  MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
  d.usage = u;
  d.storageMode = storage;
  if (samples > 1) {
    d.textureType = MTLTextureType2DMultisample;
    d.sampleCount = samples;
  }
  id<MTLTexture> t = [dev newTextureWithDescriptor:d];
  require(t != nil, fmt(@"texture allocation failed (format %lu, %lux%lu)", (unsigned long)f, (unsigned long)w, (unsigned long)h));
  return t;
}
static id<MTLCommandBuffer> cmd(NSString *label) {
  id<MTLCommandBuffer> c = [queue commandBuffer];
  require(c != nil, @"command buffer failed");
  c.label = label;
  return c;
}
static NSString *cbError(id<MTLCommandBuffer> c) {
  NSError *e = c.error;
  NSMutableString *s = [NSMutableString stringWithFormat:@"command buffer '%@' status %ld: %@", c.label, (long)c.status, err(e)];
  if (e) [s appendFormat:@" (domain %@ code %ld)", e.domain, (long)e.code];
  return s;
}
// commit, espera con límite de tiempo, comprueba el estado. Devuelve el tiempo de GPU en ms (0 si el driver no lo da).
static double wait(id<MTLCommandBuffer> c, dispatch_semaphore_t s) {
  if (dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(opt.timeoutMs * 1e6))) != 0) hang(c.label ?: @"?");
  require(c.status == MTLCommandBufferStatusCompleted, cbError(c));
  double g = c.GPUEndTime > c.GPUStartTime && c.GPUStartTime > 0 ? (c.GPUEndTime - c.GPUStartTime) * 1000 : 0;
  if (gCtx) {
    gCtx->gpuMs += g;
    gCtx->commandBuffers++;
  }
  return g;
}
static dispatch_semaphore_t commitWithSignal(id<MTLCommandBuffer> c) {
  dispatch_semaphore_t s = dispatch_semaphore_create(0);
  [c addCompletedHandler:^(id<MTLCommandBuffer>) {
    dispatch_semaphore_signal(s);
  }];
  [c commit];
  return s;
}
static double done(id<MTLCommandBuffer> c) { return wait(c, commitWithSignal(c)); }

static void dispatch1(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, NSUInteger n, NSUInteger tg = 64) {
  [e setComputePipelineState:p];
  NSUInteger t = std::min(tg, p.maxTotalThreadsPerThreadgroup);
  [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(t, 1, 1)];
}
static void dispatch2(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, NSUInteger w, NSUInteger h) {
  [e setComputePipelineState:p];
  [e dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
}
static NSUInteger rowBytes(NSUInteger width, NSUInteger bpp) { return ((width * bpp + 255) / 256) * 256; }
static id<MTLBuffer> readback(id<MTLCommandBuffer> c, id<MTLTexture> t, NSUInteger slice = 0, NSUInteger level = 0, NSUInteger bpp = 4) {
  NSUInteger w = std::max<NSUInteger>(1, t.width >> level), h = std::max<NSUInteger>(1, t.height >> level);
  NSUInteger row = rowBytes(w, bpp);
  id<MTLBuffer> b = buf(row * h);
  memset(b.contents, 0xcd, row * h);
  id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
  [e copyFromTexture:t
               sourceSlice:slice
               sourceLevel:level
              sourceOrigin:MTLOriginMake(0, 0, 0)
                sourceSize:MTLSizeMake(w, h, 1)
                  toBuffer:b
         destinationOffset:0
    destinationBytesPerRow:row
  destinationBytesPerImage:row * h];
  [e endEncoding];
  return b;
}
static void checkPixel(id<MTLBuffer> b, int r, int g, int bl, int a, int tolerance = 1, NSUInteger width = 32, NSUInteger height = 32) {
  NSUInteger row = rowBytes(width, 4);
  for (NSUInteger y = 0; y < height; y++)
    for (NSUInteger x = 0; x < width; x++) {
      auto v = (uint8_t *)b.contents + y * row + x * 4;
      require(abs(v[0] - r) <= tolerance && abs(v[1] - g) <= tolerance && abs(v[2] - bl) <= tolerance && abs(v[3] - a) <= tolerance,
              fmt(@"pixel %lu,%lu RGBA got %d,%d,%d,%d expected %d,%d,%d,%d", (unsigned long)x, (unsigned long)y, v[0], v[1], v[2], v[3], r,
                  g, bl, a));
    }
}
static const uint8_t *pixelAt(id<MTLBuffer> b, NSUInteger x, NSUInteger y, NSUInteger width = 32) {
  return (const uint8_t *)b.contents + y * rowBytes(width, 4) + x * 4;
}
static MTLRenderPassDescriptor *pass(id<MTLTexture> t) {
  MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor renderPassDescriptor];
  d.colorAttachments[0].texture = t;
  d.colorAttachments[0].loadAction = MTLLoadActionClear;
  d.colorAttachments[0].storeAction = MTLStoreActionStore;
  d.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
  return d;
}
static void checkU(id<MTLBuffer> b, NSUInteger n, std::function<uint32_t(uint32_t)> expected) {
  auto v = (uint32_t *)b.contents;
  for (uint32_t i = 0; i < n; i++)
    require(v[i] == expected(i), fmt(@"index %u: got %u expected %u", i, v[i], expected(i)));
}
static uint32_t N = 4096;

// ---- registro de pruebas -----------------------------------------------------------------------------------------
struct TestDef {
  std::string name, suite;
  std::function<NSString *()> fn;
};
static std::vector<TestDef> &registry() {
  static std::vector<TestDef> r;
  return r;
}
static void reg(const char *suite, const char *name, std::function<NSString *()> f) { registry().push_back({name, suite, f}); }
