// MetalTest - punto de entrada. Compilación unitaria: este archivo incluye el resto.
#include "common.h"
#include "driver.mm"
#include "provenance.mm"
#include "tests_core.mm"
#include "tests_more.mm"
#include "tests_extra.mm"
#include "micro.mm"
#include "compile_bench.mm"
#include "scene.mm"

static void usage() {
  puts("MetalTest " MT_VERSION " - conformidad y rendimiento de un driver Metal (pensado para NullMoth)\n"
       "\n"
       "Selección\n"
       "  --device NOMBRE           GPU por nombre (por defecto NVIDIA)\n"
       "  --suites a,b              tests, micro, compile, scene, extra (por defecto todas)\n"
       "  --tests-only | --micro-only | --compile-only | --scene-only | --extra-only\n"
       "  --only n1,pref*           solo estas pruebas (nombre exacto o prefijo con *)\n"
       "  --test-repeat N           repite cada prueba N veces (no la escena)\n"
       "  --timeout-ms N            límite por command buffer (10000); si se pasa, informe y salida 3\n"
       "  --seed N                  semilla fija: estadística reproducible y compilación 'caliente entre procesos'\n"
       "  --output report.json      --libs carpeta_de_metallibs\n"
       "  --list | --list-tests     GPUs o pruebas, y salir\n"
       "\n"
       "Driver (NullMoth). Ponen variables y relanzan el proceso; el plugin las lee al cargarse\n"
       "  --driver-log              log del plugin (ruta AIR a NIR o SPIR-V por función) junto al informe\n"
       "  --air-nir on|off          NVMTL_AIR_NIR=1/0\n"
       "  --require-air-nir         una prueba cuya función fue por SPIR-V cuenta como FAIL (implica --driver-log)\n"
       "  --driver-cold             apaga las cachés del driver (SPIR-V, constantes, reflexión, enlazado, Mesa)\n"
       "  --dispatch-time           NVMTL_DISPATCH_TIME=1: tiempo de GPU por kernel medido por el propio driver\n"
       "  --driver-env K=V          cualquier otra variable (se puede repetir)\n"
       "  --no-driver-hash          no calcular SHA-256 del plugin\n"
       "\n"
       "Backend propietario de NVIDIA (xnu-nvg)\n"
       "  --backend nvk|nvidia-proprietary   NVMTL_BACKEND: el driver Vulkan bajo el plugin Metal\n"
       "  --icd RUTA                libnvg_vulkan.dylib de xnu-nvg (NVMTL_ICD_LIB)\n"
       "  --nvmtl-plugin RUTA       carga ese NVMTLDriver (dentro de su .bundle) en el proceso en vez del instalado\n"
       "  --require-nvidia-proprietary   modo estricto: el plugin no hace fallback (NVMTL_BACKEND_STRICT=1) y una prueba\n"
       "                            cuya procedencia no se demuestre (backend, compilador, rutas, imágenes, contadores)\n"
       "                            queda FAIL o UNVERIFIED (implica --driver-log y --air-nir off)\n"
       "\n"
       "Micro\n"
       "  --micro-quick             tamaños pequeños (rápido, menos preciso)\n"
       "\n"
       "Escena\n"
       "  --width 1920 --height 1080 --preset light|high|extreme (--steps --iterations --objects)\n"
       "  --seconds 20 | --frames N --warmup-seconds 2 --repeat N --inflight 1..4\n"
       "  --pass-timing auto|stage|encoder|blit|split|counters|off   (ejecución aparte y corta)\n"
       "  --window [--vsync] [--drawables 2|3]   --unretained   --csv\n"
       "  --gui-progress            eventos de progreso para la GUI\n"
       "  --snapshot-frames 0,240   --reference otro_report.json [--ref-psnr 30 --ref-bad-pct 1 --ref-tolerance 8]\n"
       "  --no-cpu-reference        no comparar las capturas con la imagen de referencia calculada en CPU\n"
       "                            [--cpu-ref-psnr 30 --cpu-ref-bad-pct 1]; la tolerancia por canal es --ref-tolerance\n"
       "  --check-cpu-reference R.json  solo CPU: compara las capturas crudas de un informe de escena con el oráculo CPU\n");
}

static std::vector<std::string> splitList(const char *s) {
  std::vector<std::string> v;
  std::string cur;
  for (const char *p = s; *p; p++) {
    if (*p == ',') {
      if (!cur.empty()) v.push_back(cur);
      cur.clear();
    } else if (*p != ' ')
      cur += *p;
  }
  if (!cur.empty()) v.push_back(cur);
  return v;
}
static bool selected(const TestDef &t) {
  if (!opt.suites.count(t.suite)) return false;
  if (opt.only.empty()) return true;
  for (auto &p : opt.only) {
    if (!p.empty() && p.back() == '*') {
      if (t.name.compare(0, p.size() - 1, p, 0, p.size() - 1) == 0) return true;
    } else if (t.name == p)
      return true;
  }
  return false;
}

static int gPass = 0, gFail = 0, gSkip = 0;
static void runTest(const TestDef &t, int rep) {
  gCurrentTest = t.name;
  if (opt.guiProgress) { printf("MT_UI_TEST\t%s\t%s\t%d\n", t.suite.c_str(), t.name.c_str(), rep); fflush(stdout); }
  TestCtx ctx;
  gCtx = &ctx;
  Counters c0 = readCounters();
  NSDictionary *b0 = gBackendArg == "nvidia-proprietary" ? backendCounters() : nil;
  int th0 = thermal();
  uint64_t alloc0 = dev.currentAllocatedSize, fp0 = physFootprint();
  double u0, s0, u1, s1;
  cpuTimeMs(&u0, &s0);
  double t0 = nowMs();
  NSString *status = @"PASS", *detail = @"";
  @try {
    @autoreleasepool {
      detail = t.fn() ?: @"";
    }
  } @catch (NSException *e) {
    status = [e.name isEqualToString:@"Unsupported"] ? @"UNSUPPORTED" : @"FAIL";
    detail = e.reason ?: e.name;
  }
  double wall = nowMs() - t0;
  cpuTimeMs(&u1, &s1);
  Counters c1 = readCounters();
  NSDictionary *bdelta = b0 ? backendDelta(b0, backendCounters()) : nil;
  NSString *fatal = nil;
  NSDictionary *cd = counterDelta(c0, c1, &fatal);
  if (fatal && ![status isEqualToString:@"FAIL"]) {
    status = @"FAIL";
    detail = fmt(@"GPU fault counters rose during the test (%@): the result cannot be trusted. %@", fatal, detail);
  }
  NSMutableArray *fns = [[ctx.functions allObjects] mutableCopy];
  [fns sortUsingSelector:@selector(compare:)];
  NSMutableDictionary *r = [@{
    @"test" : @(t.name.c_str()),
    @"suite" : @(t.suite.c_str()),
    @"status" : status,
    @"detail" : detail,
    @"repeat" : @(rep),
    @"wall_ms" : @(wall),
    @"gpu_ms" : @(ctx.gpuMs),
    @"compile_ms" : @(ctx.compileMs),
    @"command_buffers" : @(ctx.commandBuffers),
    @"cpu_user_ms" : @(u1 - u0),
    @"cpu_sys_ms" : @(s1 - s0),
    @"pipelines" : ctx.pipelines,
    @"functions" : fns,
    @"metrics" : ctx.metrics,
    @"counters_delta" : cd,
    @"thermal" : @[ @(th0), @(thermal()) ],
    @"allocated_bytes_delta" : @((long long)dev.currentAllocatedSize - (long long)alloc0),
    @"footprint_bytes_delta" : @((long long)physFootprint() - (long long)fp0)
  } mutableCopy];
  if (bdelta) r[@"backend_delta"] = bdelta;
  [results addObject:r];
  gCtx = nullptr;
  if ([status isEqualToString:@"PASS"]) gPass++;
  else if ([status isEqualToString:@"FAIL"]) gFail++;
  else gSkip++;
  printf("%-11s %-44s %9.1f ms  %s\n", status.UTF8String, t.name.c_str(), wall, detail.UTF8String);
  fflush(stdout);
  flush();
}

int main(int argc, const char **argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  @autoreleasepool {
    registerCoreTests();
    registerCoreTests2();
    registerMoreTests();
    registerRasterTests();
    registerTextureTests();
    registerExtraTests();
    registerMicro();
    registerCompile();
    registerScene();

    NSString *device = @"NVIDIA", *outArg = @"report.json", *libs = nil;
    bool list = false, listTests = false, driverCold = false, dispatchTime = false;
    std::string airNir, preset = "high";
    long steps = -1, iterations = -1, objects = -1;
    std::vector<std::string> extraEnv;
    NSString *checkCpuRef = nil;
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      auto val = [&]() -> const char * {
        if (i + 1 >= argc) {
          fprintf(stderr, "%s necesita un valor\n", a.c_str());
          exit(2);
        }
        return argv[++i];
      };
      if (a == "--help" || a == "-h") {
        usage();
        return 0;
      } else if (a == "--device") device = @(val());
      else if (a == "--output") outArg = @(val());
      else if (a == "--libs") libs = @(val());
      else if (a == "--list") list = true;
      else if (a == "--list-tests") listTests = true;
      else if (a == "--suites") {
        auto v = splitList(val());
        opt.suites = std::set<std::string>(v.begin(), v.end());
      } else if (a == "--tests-only") opt.suites = {"tests"};
      else if (a == "--micro-only") opt.suites = {"micro"};
      else if (a == "--compile-only") opt.suites = {"compile"};
      else if (a == "--scene-only") opt.suites = {"scene"};
      else if (a == "--extra-only") opt.suites = {"extra"};
      else if (a == "--only") {
        auto v = splitList(val());
        opt.only.insert(opt.only.end(), v.begin(), v.end());
      } else if (a == "--test-repeat") opt.testRepeat = atoi(val());
      else if (a == "--timeout-ms") opt.timeoutMs = atof(val());
      else if (a == "--seed") {
        opt.seed = strtoull(val(), nullptr, 0);
        opt.seedGiven = true;
      } else if (a == "--driver-log") opt.driverLog = true;
      else if (a == "--air-nir") airNir = val();
      else if (a == "--require-air-nir") opt.requireAirNir = opt.driverLog = true;
      else if (a == "--driver-cold") driverCold = true;
      else if (a == "--dispatch-time") dispatchTime = true;
      else if (a == "--driver-env") extraEnv.push_back(val());
      else if (a == "--no-driver-hash") opt.hashDriver = false;
      else if (a == "--backend") gBackendArg = val();
      else if (a == "--icd") gIcdArg = val();
      else if (a == "--nvmtl-plugin") gPluginArg = val();
      else if (a == "--require-nvidia-proprietary") gRequireProprietary = opt.driverLog = true;
      else if (a == "--micro-quick") opt.microQuick = true;
      else if (a == "--width") opt.w = (NSUInteger)atol(val());
      else if (a == "--height") opt.h = (NSUInteger)atol(val());
      else if (a == "--seconds") opt.seconds = atof(val());
      else if (a == "--frames") opt.frames = atol(val());
      else if (a == "--warmup-seconds") opt.warmup = atof(val());
      else if (a == "--repeat") opt.repeat = atoi(val());
      else if (a == "--inflight") opt.inflight = atoi(val());
      else if (a == "--preset") preset = val();
      else if (a == "--steps") steps = atol(val());
      else if (a == "--iterations") iterations = atol(val());
      else if (a == "--objects") objects = atol(val());
      else if (a == "--pass-timing") opt.passTiming = val();
      else if (a == "--window") opt.window = true;
      else if (a == "--gui-progress") opt.guiProgress = true;
      else if (a == "--vsync") opt.vsync = true;
      else if (a == "--drawables") opt.drawables = atoi(val());
      else if (a == "--unretained") opt.unretained = true;
      else if (a == "--csv") opt.csv = true;
      else if (a == "--snapshot-frames") {
        opt.snapFrames.clear();
        for (auto &s : splitList(val())) opt.snapFrames.push_back(atol(s.c_str()));
        if (opt.snapFrames.empty()) opt.snapFrames = {0};
      } else if (a == "--reference") opt.reference = [@(val()) stringByStandardizingPath];
      else if (a == "--ref-psnr") opt.refPsnr = atof(val());
      else if (a == "--ref-bad-pct") opt.refBadPct = atof(val());
      else if (a == "--ref-tolerance") opt.refTolerance = atoi(val());
      else if (a == "--no-cpu-reference") opt.cpuReference = false;
      else if (a == "--cpu-ref-psnr") opt.cpuRefPsnr = atof(val());
      else if (a == "--cpu-ref-bad-pct") opt.cpuRefBadPct = atof(val());
      else if (a == "--check-cpu-reference") checkCpuRef = [@(val()) stringByStandardizingPath];
      else {
        fprintf(stderr, "Opción desconocida: %s (--help)\n", a.c_str());
        return 2;
      }
    }
    if (listTests) {
      for (auto &t : registry()) printf("%s\t%s\n", t.suite.c_str(), t.name.c_str());
      return 0;
    }
    opt.preset = preset;
    if (preset == "light") opt.steps = 64, opt.iterations = 7, opt.objects = 256;
    else if (preset == "extreme") opt.steps = 256, opt.iterations = 14, opt.objects = 16384;
    else if (preset != "high") {
      fprintf(stderr, "--preset: light, high o extreme\n");
      return 2;
    }
    if (steps > 0) opt.steps = (uint32_t)steps;
    if (iterations > 0) opt.iterations = (uint32_t)iterations;
    if (objects > 0) opt.objects = (uint32_t)objects;
    if (opt.w < 64 || opt.h < 64 || opt.w > 7680 || opt.h > 4320 || !std::isfinite(opt.seconds) || opt.seconds < 0.5 || opt.seconds > 3600 ||
        opt.inflight < 1 || opt.inflight > 4 || opt.repeat < 1 || opt.repeat > 100 || opt.testRepeat < 1 || opt.timeoutMs < 100 ||
        opt.objects < 1 || opt.objects > 1000000 || opt.frames < 0 || opt.warmup < 0) {
      fprintf(stderr, "Valores fuera de rango (--help)\n");
      return 2;
    }
    for (auto &s : opt.suites)
      if (s != "tests" && s != "micro" && s != "compile" && s != "scene" && s != "extra") {
        fprintf(stderr, "--suites: tests, micro, compile, scene, extra\n");
        return 2;
      }

    if (checkCpuRef) return sceneCpuReferenceCheck(checkCpuRef);  // CPU only: no device, no driver

    output = [outArg stringByStandardizingPath];
    if (!output.isAbsolutePath) output = [[[NSFileManager defaultManager] currentDirectoryPath] stringByAppendingPathComponent:output];
    outBase = [output.pathExtension isEqualToString:@"json"] ? output.stringByDeletingPathExtension : output;

    // interruptores del driver y re-exec
    NSMutableDictionary *requested = [NSMutableDictionary dictionary];
    auto env = [&](const char *k, std::string v) {
      gDriverEnv.push_back({k, v});
      requested[@(k)] = @(v.c_str());
    };
    if (opt.driverLog) {
      gDriverLogPath = [outBase stringByAppendingString:@".driver.log"];
      env("NVMTL_LOG_PATH", gDriverLogPath.UTF8String);
      if (!getenv("METALTEST_ENV_APPLIED")) [[NSFileManager defaultManager] removeItemAtPath:gDriverLogPath error:nil];
    }
    if (!airNir.empty()) {
      if (airNir != "on" && airNir != "off") {
        fprintf(stderr, "--air-nir on|off\n");
        return 2;
      }
      env("NVMTL_AIR_NIR", airNir == "on" ? "1" : "0");
    }
    if (driverCold) {
      env("NVMTL_SPVCACHE_OFF", "1");
      env("NVMTL_FCCACHE_OFF", "1");
      env("NVMTL_REFLCACHE_OFF", "1");
      env("NVMTL_LINKCACHE_OFF", "1");
      env("MESA_SHADER_CACHE_DISABLE", "true");
    }
    if (dispatchTime) env("NVMTL_DISPATCH_TIME", "1");
    if (gRequireProprietary) {
      if (!gBackendArg.empty() && gBackendArg != "nvidia-proprietary") {
        fprintf(stderr, "--require-nvidia-proprietary con --backend %s\n", gBackendArg.c_str());
        return 2;
      }
      if (airNir == "on" || opt.requireAirNir) {
        fprintf(stderr, "--require-nvidia-proprietary: AIR a NIR es de NVK y no existe en ese backend\n");
        return 2;
      }
      gBackendArg = "nvidia-proprietary";
      env("NVMTL_BACKEND_STRICT", "1");
      env("NVMTL_AIR_NIR", "0");
    }
    if (!gBackendArg.empty()) {
      if (gBackendArg != "nvk" && gBackendArg != "nvidia-proprietary") {
        fprintf(stderr, "--backend nvk|nvidia-proprietary\n");
        return 2;
      }
      env("NVMTL_BACKEND", gBackendArg);
    }
    if (gBackendArg == "nvidia-proprietary") {
      if (gIcdArg.empty() && getenv("NVMTL_ICD_LIB")) gIcdArg = getenv("NVMTL_ICD_LIB");
      if (gIcdArg.empty()) {
        fprintf(stderr, "--backend nvidia-proprietary necesita --icd RUTA/libnvg_vulkan.dylib\n");
        return 2;
      }
    }
    if (!gIcdArg.empty()) {
      char rp[PATH_MAX];
      if (!realpath(gIcdArg.c_str(), rp)) {
        fprintf(stderr, "--icd %s: no existe\n", gIcdArg.c_str());
        return 2;
      }
      env("NVMTL_ICD_LIB", rp);
    }
    if (!gPluginArg.empty()) {
      char rp[PATH_MAX];
      if (!realpath(gPluginArg.c_str(), rp)) {
        fprintf(stderr, "--nvmtl-plugin %s: no existe\n", gPluginArg.c_str());
        return 2;
      }
      gPluginArg = rp;
      env("NVMTL_ENABLE", "1");
    }
    for (auto &kv : extraEnv) {
      size_t eq = kv.find('=');
      if (eq == std::string::npos || eq == 0) {
        fprintf(stderr, "--driver-env K=V\n");
        return 2;
      }
      env(kv.substr(0, eq).c_str(), kv.substr(eq + 1));
    }
    reexecWithDriverEnv(argc, argv);

    NSArray<id<MTLDevice>> *devices = nil;
    if (!gPluginArg.empty()) {
      // el plugin de desarrollo en este proceso: el instalado no se carga (MTLCopyAllDevices no se llama)
      id<MTLDevice> pd = loadPluginDevice(gPluginArg.c_str());
      if (!pd) return 2;
      devices = @[ pd ];
      printf("plugin %s cargado en este proceso (--nvmtl-plugin)\n", gPluginArg.c_str());
    } else
      devices = MTLCopyAllDevices();
    for (id<MTLDevice> d in devices) printf("GPU %s registryID=0x%llx\n", d.name.UTF8String, (unsigned long long)d.registryID);
    if (list) return 0;
    for (id<MTLDevice> d in devices)
      if ([d.name rangeOfString:device options:NSCaseInsensitiveSearch].location != NSNotFound) {
        if (dev) {
          fprintf(stderr, "Varias GPUs coinciden con '%s': usa un nombre más concreto\n", device.UTF8String);
          return 2;
        }
        dev = d;
      }
    if (!dev) {
      fprintf(stderr, "No hay GPU Metal que coincida con '%s'\n", device.UTF8String);
      return 2;
    }
    queue = [dev newCommandQueue];
    if (!queue) return 2;
    root = libs ?: [[[NSProcessInfo processInfo].arguments[0] stringByStandardizingPath] stringByDeletingLastPathComponent];
    results = [NSMutableArray array];
    gLibs = [NSMutableDictionary dictionary];
    gLibInfo = [NSMutableDictionary dictionary];
    gPipelines = [NSMutableArray array];
    NSISO8601DateFormatter *iso = [NSISO8601DateFormatter new];
    NSMutableDictionary *options = [@{
      @"suites" : [[NSArray arrayWithObjects:@"tests", @"micro", @"compile", @"scene", @"extra", nil]
          filteredArrayUsingPredicate:[NSPredicate predicateWithBlock:^BOOL(NSString *s, NSDictionary *) {
            return opt.suites.count(s.UTF8String) > 0;
          }]],
      @"test_repeat" : @(opt.testRepeat),
      @"timeout_ms" : @(opt.timeoutMs),
      @"seed" : opt.seedGiven ? (id)@(opt.seed) : (id)[NSNull null],
      @"micro_quick" : @(opt.microQuick),
      @"driver_log" : @(opt.driverLog),
      @"require_air_nir" : @(opt.requireAirNir),
      @"backend" : gBackendArg.empty() ? (id)[NSNull null] : (id)@(gBackendArg.c_str()),
      @"icd" : gIcdArg.empty() ? (id)[NSNull null] : (id)@(gIcdArg.c_str()),
      @"nvmtl_plugin" : gPluginArg.empty() ? (id)[NSNull null] : (id)@(gPluginArg.c_str()),
      @"require_nvidia_proprietary" : @(gRequireProprietary)
    } mutableCopy];
    NSMutableArray *onlyArr = [NSMutableArray array];
    for (auto &s : opt.only) [onlyArr addObject:@(s.c_str())];
    options[@"only"] = onlyArr;
    report = [@{
      @"schema" : @2,
      @"name" : @"MetalTest",
      @"version" : @MT_VERSION,
      @"gpu" : dev.name,
      @"registry_id" : fmt(@"0x%llx", (unsigned long long)dev.registryID),
      @"os" : [NSProcessInfo processInfo].operatingSystemVersionString,
      @"metal3" : @([dev supportsFamily:MTLGPUFamilyMetal3]),
      @"raytracing_advertised" : @(dev.supportsRaytracing),
      @"argument_buffer_tier" : @(dev.argumentBuffersSupport),
      @"recommended_working_set_bytes" : @(dev.recommendedMaxWorkingSetSize),
      @"started" : [iso stringFromDate:[NSDate date]],
      @"system" : systemInfo(),
      @"device" : deviceInfo(),
      @"options" : options,
      @"driver_env" : @{
        @"requested" : requested,
        @"seen_by_process" : driverEnvSeen(),
        @"applied_by_relaunch" : @(getenv("METALTEST_ENV_APPLIED") != nullptr),
        @"running_as_root" : @(geteuid() == 0)
      },
      @"air_to_nir_route" : @"UNVERIFIED: run with --driver-log",
      @"tests" : results,
      @"libraries" : gLibInfo,
      @"pipelines" : gPipelines,
      @"complete" : @NO
    } mutableCopy];
    report[@"driver"] = driverIdentity();
    if (!gPluginArg.empty()) {
      // el plugin que hace el trabajo es el de --nvmtl-plugin, no el que nombra el IORegistry
      NSMutableDictionary *dd = [report[@"driver"] mutableCopy];
      NSString *pp = @(gPluginArg.c_str());
      NSString *bundle = [[[pp stringByDeletingLastPathComponent] stringByDeletingLastPathComponent] stringByDeletingLastPathComponent];
      dd[@"plugin_registry_name_bundle"] = dd[@"plugin_bundle"] ?: [NSNull null];
      dd[@"plugin_bundle"] = bundle;
      dd[@"plugin_injected"] = @{@"path" : pp, @"sha256" : sha256File(pp) ?: @"?", @"uuid" : ({
                                   NSString *u = @"?";
                                   for (uint32_t i = 0; i < _dyld_image_count(); i++)
                                     if (const char *n = _dyld_get_image_name(i))
                                       if ([realPath(@(n)) isEqualToString:realPath(pp)]) u = imageUUID(_dyld_get_image_header(i)) ?: @"?";
                                   u; })};
      dd[@"plugin_version"] = [NSString stringWithFormat:@"%@ (development build, --nvmtl-plugin)", dd[@"plugin_version"] ?: @"?"];
      report[@"driver"] = dd;
    }
    flush();
    NSDictionary *drv = report[@"driver"];
    printf("Driver: %s %s | plugin %s | %s\n", [drv[@"nullmoth_driver_version"] ?: @"(sin /Library/NullMoth/driver-version)" UTF8String],
           [drv[@"plugin_version"] ?: @"?" description].UTF8String, [drv[@"plugin_bundle"] ?: @"?" description].UTF8String,
           opt.driverLog ? "log del driver activado" : "sin log del driver (--driver-log para verificar AIR a NIR)");
    if (geteuid() == 0) printf("Aviso: como root el plugin ignora sus interruptores y no escribe log.\n");

    int selectedCount = 0;
    for (auto &t : registry()) {
      if (!selected(t)) continue;
      selectedCount++;
      int reps = t.suite == "scene" ? 1 : opt.testRepeat;
      for (int r = 0; r < reps; r++) runTest(t, r);
    }
    if (!selectedCount) {
      fprintf(stderr, "Ninguna prueba seleccionada (--list-tests)\n");
      return 2;
    }
    gCurrentTest = "(final)";
    finishDriverLog();
    finishProvenance(gDriverLogPath ? &gDriverLogParsed : nullptr);
    // finishDriverLog puede haber cambiado estados (--require-air-nir): recontar
    gPass = gFail = gSkip = gUnverified = 0;
    for (NSDictionary *r in results) {
      NSString *s = r[@"status"];
      if ([s isEqualToString:@"PASS"]) gPass++;
      else if ([s isEqualToString:@"UNVERIFIED"]) gUnverified++;
      else if ([s isEqualToString:@"FAIL"] || [s isEqualToString:@"TIMEOUT"]) gFail++;
      else gSkip++;
    }
    double pipeMs = 0;
    for (NSDictionary *p in gPipelines) pipeMs += [p[@"ms"] doubleValue];
    report[@"pipelines_total"] = @{@"count" : @(gPipelines.count), @"ms" : @(pipeMs)};
    report[@"counters_end"] = countersDict(readCounters());
    report[@"finished"] = [iso stringFromDate:[NSDate date]];
    report[@"summary"] = @{@"pass" : @(gPass), @"fail" : @(gFail), @"unsupported" : @(gSkip), @"unverified" : @(gUnverified)};
    report[@"complete"] = @YES;
    flush();
    printf("PASS %d FAIL %d UNSUPPORTED %d UNVERIFIED %d | AIR a NIR: %s | NVIDIA propietario: %s | %s\n", gPass, gFail, gSkip, gUnverified,
           [report[@"air_to_nir_route"] description].UTF8String,
           report[@"nvidia_proprietary"] ? [report[@"nvidia_proprietary"][@"verdict"] UTF8String] : "no pedido", output.UTF8String);
    return gFail ? 1 : (gRequireProprietary && gUnverified) ? 4 : 0;
  }
}
